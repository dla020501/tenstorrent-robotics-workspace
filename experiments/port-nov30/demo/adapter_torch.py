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
root=Path(__file__).parent.resolve();source=root/'src/VLA-Adapter'
for n in ['prismatic','prismatic.training','prismatic.models','prismatic.vla','prismatic.extern','prismatic.extern.hf']:
    m=types.ModuleType(n);m.__path__=[str(source/n.replace('.','/'))];sys.modules[n]=m
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction,OpenVLAConfig
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor
from prismatic.models.action_heads import L1RegressionActionHead
from prismatic.models.projectors import ProprioProjector
torch.set_num_threads(6);torch.set_float32_matmul_precision('highest')

base=root/'downloads/VLA-Adapter-Object'
cfg=OpenVLAConfig.from_pretrained(base)
net=OpenVLAForActionPrediction.from_pretrained(base,config=cfg,torch_dtype=torch.float32,attn_implementation='eager',low_cpu_mem_usage=True).eval().requires_grad_(False)
net.vision_backbone.set_num_images_in_input(2)
stats=json.loads((base/'dataset_statistics.json').read_text());key=next(iter(stats));net.norm_stats=stats
head=L1RegressionActionHead(input_dim=896,hidden_dim=896,action_dim=7,use_pro_version=True)
prop=ProprioProjector(llm_dim=896,proprio_dim=8)
for module,filename in [(head,'action_head--checkpoint.pt'),(prop,'proprio_projector--checkpoint.pt')]:
    state=torch.load(base/filename,map_location='cpu',weights_only=True)
    module.load_state_dict({k.removeprefix('module.'):v for k,v in state.items()},strict=True)
    module.float().eval().requires_grad_(False)
tok=AutoTokenizer.from_pretrained(base);image_proc=PrismaticImageProcessor.from_pretrained(base);be=TTBackend(device_ids=[0])
class Dense(TTLinear):
    def forward(self,x):return super().forward(x.float()).to(x.dtype)
head.model.fc2=Dense(head.model.fc2.float(),be).requires_grad_(True)
cached=[]
real_predict=head.predict_action
def capture(actions_hidden_states,proprio=None,proprio_projector=None,phase="Inference"):
    if collecting:cached.append((actions_hidden_states.detach().clone(),proprio.detach().clone()))
    return real_predict(actions_hidden_states,proprio=proprio,proprio_projector=proprio_projector,phase=phase)
head.predict_action=capture
collecting=True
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
p=next(Path('/data/libero/libero_object').glob('*alphabet*'))
task=p.stem.removesuffix('_demo').replace('_',' ')
samples=[]
with h5py.File(p) as f:
    for demo,t in [(8,24),(9,48),(46,32)]+[(12,16),(16,24),(20,32),(24,40),(28,48),(32,56),(36,64),(40,72)]:
        d=f[f'data/demo_{demo}'];o=d['obs'];y=d['actions'][t+1:t+9].astype(np.float32);y[:,6]=(1-y[:,6])/2
        samples.append(((task,o['agentview_rgb'][t][::-1,::-1],o['eye_in_hand_rgb'][t][::-1,::-1],np.r_[o['ee_states'][t],o['gripper_states'][t]]),torch.tensor(norm(y,stats[key]['action']),dtype=torch.float32)[None]))

out=Path('/data/s2/minseok/port-nov30/demo/results/adapter_torch.json')
pars=[p for p in head.parameters() if p.requires_grad]
initial=[p.detach().clone() for p in pars]
def restore(vals):
    with torch.no_grad():
        for p,w in zip(pars,vals):p.copy_(w)
res=dict(scope='published VLA-Adapter/LIBERO-Object-Pro. All Linear weights in the Pro action head trainable, MHA math/LayerNorm and VLM on CPU. Original L1 objective and Training perturbation, two SGD steps, batch1, fixed seed. No backbone fine-tuning.',linears=sum(isinstance(m,Dense) for m in head.modules()),parameters=sum(p.numel() for p in pars),training={},rollouts=[])
res['scope']='Frozen full FP32 CPU backbone, action head and preprocessing; only final action head projection trained, CPU optimizer and bias, selected backend computes projection and its weight gradient. Two SGD L1 steps.'
be.enabled=False
for s,y in samples:action(*s)
collecting=False
assert len(cached)==len(samples)
res['float_parameter_elements']={k:dict(collections.Counter({str(dtype):sum(p.numel() for p in mod.parameters() if p.dtype==dtype) for dtype in {p.dtype for p in mod.parameters()}})) for k,mod in {'backbone':net,'action_head':head,'proprio':prop}.items()}
assert all(set(counts)=={'torch.float32'} for counts in res['float_parameter_elements'].values()),res['float_parameter_elements']
res['seed']=7;res['chip']=os.environ['TT_VISIBLE_DEVICES'];res['inference_scope']='CPU FP32 frozen policy; only trainable final output projection uses selected evaluation backend'
res['error_arithmetic']='FP32 subtraction, abs and mean'
out.write_text(json.dumps(res,indent=2))
params={};before={}
def loss(i):
    h,pr=cached[i];torch.manual_seed(66+i)
    a=real_predict(h,proprio=pr,proprio_projector=prop,phase='Training')
    return (a.float()-samples[i][1]).abs().mean()
for mode in ('cpu','tt'):
    if mode=='tt':select_device()
    restore(initial);be.enabled=mode=='tt';before[mode]=action(*samples[2][0])
    with torch.no_grad():b=[float(loss(i)) for i in range(len(samples))]
    opt=torch.optim.SGD(pars,lr=1e-5)
    for i in range(2):
        opt.zero_grad(set_to_none=True);loss(i).backward();opt.step()
    with torch.no_grad():a=[float(loss(i)) for i in range(len(samples))]
    params[mode]=[p.detach().clone() for p in pars];res['training'][mode]=dict(before=b,after=a);out.write_text(json.dumps(res,indent=2));print(mode,b,a,flush=True)
    record_update(res,mode,initial,params[mode])
    if mode=='tt': release_device(be)
d=before['cpu']-before['tt'];assert d.dtype in (np.float32,torch.float32),d.dtype;res.update(mae6=float(abs(d[:,:6]).mean()),maxabs6=float(abs(d[:,:6]).max()),counts=dict(be.counts),max_weight_difference=max(float((a-b).abs().max()) for a,b in zip(params['cpu'],params['tt'])));out.write_text(json.dumps(res,indent=2))
write_summary("adapter_torch",res)
params['base']=initial
for event in os.environ.get('ROLLOUT_PLAN','').split():
    tr,ev,init_id=event.split('/')
    os.environ['INIT_ID']=init_id
    if ev=='tt':select_device()

    restore(params[tr]);be.enabled=ev=='tt';os.environ['REPLAY_SERIES']='adapter_torch-'+tr+'-'+ev+'-init'+init_id;row=evaluate(action,'libero_object')
    res['rollouts'].append(dict(train=tr,eval=ev,init_id=int(init_id),**row));out.write_text(json.dumps(res,indent=2));print(row,flush=True)
    if ev=='tt': release_device(be)
    write_summary("adapter_torch",res)
be.close()

