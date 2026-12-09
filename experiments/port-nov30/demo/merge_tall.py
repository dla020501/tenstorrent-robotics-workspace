import os
import collections
from audit import select_device, release_device, record_update, write_summary
import sys,types,json,torch,numpy as np,h5py
from pathlib import Path
from PIL import Image
from torch import nn
from safetensors import safe_open
from transformers import AutoTokenizer
from vector_backend import TTLinear,TTBackend
from sim_eval import evaluate
root=Path(__file__).parent.resolve();source=root/'src/MergeVLA'
for n in ['prismatic','prismatic.training','prismatic.models','prismatic.vla','prismatic.extern','prismatic.extern.hf']:
    m=types.ModuleType(n);m.__path__=[str(source/n.replace('.','/'))];sys.modules[n]=m
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction,OpenVLAConfig
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor
from prismatic.models.action_heads import L1RegressionActionHead
from prismatic.models.projectors import ProprioProjector
torch.set_num_threads(6);torch.set_float32_matmul_precision('highest')
dirs=[root/'downloads/MergeVLA-LIBERO'/s for s in ('Object','Spatial','Goal','Long10')]
base=dirs[0]
cfg=OpenVLAConfig.from_pretrained(base)
net=OpenVLAForActionPrediction.from_pretrained(base,config=cfg,torch_dtype=torch.float32,attn_implementation='eager',low_cpu_mem_usage=True)
net.vision_backbone.set_num_images_in_input(2)
net.eval().requires_grad_(False)
stats=json.loads((base/'dataset_statistics.json').read_text());key=next(iter(stats));net.norm_stats=stats
readers=[safe_open(d/'model.safetensors',framework='pt') for d in dirs]
sd=torch.load(root/'downloads/merge_base.pt',weights_only=True,mmap=True,map_location='cpu')['model']
raw={}
for group,mapping in sd.items():
    for k,v in mapping.items():
        full=group+'.'+k
        for a,b in [('llm_backbone.llm','language_model'),('projector.projector.0','projector.fc1'),('projector.projector.2','projector.fc2'),('projector.projector.4','projector.fc3')]:full=full.replace(a,b)
        raw[full]=v
from timm.layers import resample_abs_pos_embed
for tag,group in [('dino','featurizer'),('siglip','fused_featurizer')]:
    with safe_open(root/'downloads'/('merge_'+tag+'.safetensors'),framework='pt') as r0:
        for k in r0.keys():
            raw['vision_backbone.'+group+'.'+k.replace('gamma','scale_factor')]=r0.get_tensor(k)
mask_stats={}
with torch.no_grad():
    mapped=net.state_dict()
    for k in readers[0].keys():
        orig=readers[0].get_tensor(k).float()
        if k not in mapped:raise KeyError(k)
        a=[r.get_tensor(k).float() for r in readers]
        if not all(torch.equal(orig,z) for z in a[1:]):
            if k=='action_queries.weight':mapped[k].copy_(sum(z.float()*.25 for z in a));continue
            if k not in raw:raise KeyError('No source base for differing tensor '+k)
            base_weight=raw[k].to(orig.dtype)
            if k.endswith('pos_embed') and base_weight.shape!=orig.shape:
                size=round(orig.shape[1]**.5)
                base_weight=resample_abs_pos_embed(raw[k],(size,size),num_prefix_tokens=0).to(orig.dtype)
            if base_weight.shape!=orig.shape:raise RuntimeError((k,base_weight.shape,orig.shape))
            tv=[z-base_weight for z in [a[1],a[0],a[2],a[3]]]
            total=torch.zeros_like(tv[0])
            for delta in tv:total+=delta
            local=tv[1];mask=(local.abs()>0.6*(total-local).abs())
            mapped[k].copy_(base_weight+total*mask)
            mask_stats[k]=[int(mask.sum()),mask.numel()]
def mix(module,filename,head=False):
    ds=[torch.load(d/filename,weights_only=True,map_location='cpu') for d in dirs]
    result={}
    for k,w in ds[0].items():
        keep=head and ('fc2' in k or 'layer_norm2' in k or '23.' in k)
        result[k.removeprefix("module.")]=w if keep else sum(d[k].float()*.25 for d in ds)
    module.load_state_dict(result);return module.eval().float().requires_grad_(False)
head=mix(L1RegressionActionHead(input_dim=896,hidden_dim=896,action_dim=7),'action_head--checkpoint.pt',True)
prop=mix(ProprioProjector(llm_dim=896,proprio_dim=8),'proprio_projector--checkpoint.pt')
tok=AutoTokenizer.from_pretrained(base);image_proc=PrismaticImageProcessor.from_pretrained(base)
be=TTBackend(device_ids=[0])
class Last(nn.Module):
    def __init__(self,l):
        super().__init__();self.layer=TTLinear(l.float(),be);self.cache=None
    def forward(self,x):
        self.cache=x.detach().float();return self.layer(self.cache).to(x.dtype)
last=Last(head.model.fc2);head.model.fc2=last
last.layer.requires_grad_(True)
def norm(x,stat):
    x=np.asarray(x,dtype=np.float32)
    lo=np.array(stat['q01'],dtype=np.float32);hi=np.array(stat['q99'],dtype=np.float32);mask=stat.get('mask',np.ones_like(lo,dtype=bool))
    return np.clip(np.where(mask,2*(x-lo)/(hi-lo+1e-8)-1,x),-1,1)
def action(task,im,wrist,st):
    processed=[]
    for img in (im,wrist):
        p=Image.fromarray(img).resize((224,224),Image.Resampling.LANCZOS)
        p=p.crop((6,6,218,218)).resize((224,224),Image.Resampling.BILINEAR)
        processed.append(image_proc(p,return_tensors='pt')['pixel_values'])
    prompt='<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat action should the robot take to '+task.lower()+'?<|im_end|>\n<|im_start|>assistant\n'
    args=tok(prompt,return_tensors='pt');pixels=torch.cat(processed,1).float()
    with torch.no_grad(): a,_=net.predict_action(**args,pixel_values=pixels,proprio=norm(st,stats[key]['proprio']),proprio_projector=prop,action_head=head,unnorm_key=key,do_sample=False)
    assert a.dtype==np.float32,a.dtype
    a[:,6]=-np.sign(2*a[:,6]-1);return a
initial={k:v.clone() for k,v in last.layer.state_dict().items()}
p=next(Path('/data/libero/libero_object').glob('*alphabet*'))
task=p.stem.removesuffix('_demo').replace('_',' ')
samples=[]
with h5py.File(p) as f:
    for demo,t in [(8,24),(9,48),(11,32)]+[(12,16),(16,24),(20,32),(24,40),(28,48),(32,56),(36,64),(40,72)]:
        d=f[f'data/demo_{demo}'];o=d['obs'];y=d['actions'][t+1:t+9].astype(np.float32);y[:,6]=(1-y[:,6])/2
        samples.append(((task,o['agentview_rgb'][t][::-1,::-1],o['eye_in_hand_rgb'][t][::-1,::-1],np.r_[o['ee_states'][t],o['gripper_states'][t]]),torch.tensor(norm(y,stats[key]['action']),dtype=torch.float32)[None]))
output=Path('/data/s2/minseok/port-nov30/demo/results/merge_tall.json');res={'recipe':'4-expert TATallMask lambda0.6 Object task selected; AQ, proprio and common head equal averaged; Object specialist fc2, layer_norm2 and block 23; no dynamic router','train':{},'rollouts':[]}
res.update(masked_tensors=len(mask_stats),mask_on=sum(x[0] for x in mask_stats.values()),mask_total=sum(x[1] for x in mask_stats.values()))
res['float_parameter_elements']={k:dict(collections.Counter({str(dtype):sum(p.numel() for p in mod.parameters() if p.dtype==dtype) for dtype in {p.dtype for p in mod.parameters()}})) for k,mod in {'backbone':net,'action_head':head,'proprio':prop}.items()}
assert all(set(counts)=={'torch.float32'} for counts in res['float_parameter_elements'].values()),res['float_parameter_elements']
res['seed']=7;res['chip']=os.environ['TT_VISIBLE_DEVICES'];res['inference_scope']='CPU FP32 frozen policy; only trainable final output projection uses selected evaluation backend'
res['error_arithmetic']='FP32 subtraction, abs and mean'
output.write_text(json.dumps(res,indent=2))
params={};before={}
for mode in ['cpu','tt']:
    if mode=='tt':select_device()
    be.enabled=mode=='tt';last.layer.load_state_dict(initial);h=[]
    for i,(s,y) in enumerate(samples):
        a=action(*s);h.append(last.cache)
        if i==2:before[mode]=a
    def loss(i):return (last.layer(h[i])-samples[i][1]).abs().mean()
    with torch.no_grad(): v0=[loss(i).item() for i in range(len(samples))]
    opt=torch.optim.SGD(last.layer.parameters(),lr=.0001)
    for i in range(2):
        opt.zero_grad();loss(i).backward();opt.step()
    with torch.no_grad(): vf=[loss(i).item() for i in range(len(samples))]
    params[mode]={k:v.clone() for k,v in last.layer.state_dict().items()}
    res['train'][mode]={'before':v0,'after':vf};output.write_text(json.dumps(res,indent=2));print(mode,res['train'][mode],flush=True)
    record_update(res,mode,initial,params[mode])
    if mode=='tt': release_device(be)
d=before['cpu']-before['tt'];assert d.dtype in (np.float32,torch.float32),d.dtype;res.update(mae6=float(abs(d[:,:6]).mean()),maxabs6=float(abs(d[:,:6]).max()),n_trainable=sum(v.numel() for v in last.layer.parameters()),counts=dict(be.counts),max_weight_difference=max(float((params['cpu'][k]-params['tt'][k]).abs().max()) for k in params['cpu']));output.write_text(json.dumps(res,indent=2))
write_summary("merge_tall",res)
params['base']=initial
for event in os.environ.get('ROLLOUT_PLAN','').split():
    tr,ev,init_id=event.split('/')
    os.environ['INIT_ID']=init_id
    if ev=='tt':select_device()

    be.enabled=ev=='tt';last.layer.load_state_dict(params[tr])
    os.environ['REPLAY_SERIES']='merge_tall-'+tr+'-'+ev+'-init'+init_id
    r=evaluate(action,'libero_object');res['rollouts'].append(dict(train=tr,eval=ev,init_id=int(init_id),**r));output.write_text(json.dumps(res,indent=2));print(r)
    if ev=='tt': release_device(be)
    write_summary("merge_tall",res)
be.close()

