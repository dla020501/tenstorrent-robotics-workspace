import sys,types,json,torch,numpy as np,h5py
from pathlib import Path
from PIL import Image
from torch import nn
from safetensors import safe_open
from transformers import AutoTokenizer
from tt_smolvla.tt_backend import TTLinear,TTBackend
from sim_eval import evaluate
root=Path(__file__).parent.resolve();source=root/'src/MergeVLA'
for n in ['prismatic','prismatic.training','prismatic.models','prismatic.vla','prismatic.extern','prismatic.extern.hf']:
    m=types.ModuleType(n);m.__path__=[str(source/n.replace('.','/'))];sys.modules[n]=m
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction,OpenVLAConfig
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor
from prismatic.models.action_heads import L1RegressionActionHead
from prismatic.models.projectors import ProprioProjector
torch.set_num_threads(5)
dirs=[root/'downloads/MergeVLA-LIBERO'/s for s in ('Object','Spatial','Goal','Long10')]
if sys.argv[1]=='expert':dirs=dirs[:1]
base=dirs[0]
cfg=OpenVLAConfig.from_pretrained(base)
net=OpenVLAForActionPrediction.from_pretrained(base,config=cfg,torch_dtype=torch.bfloat16,attn_implementation='eager',low_cpu_mem_usage=True)
net.vision_backbone.set_num_images_in_input(2)
net.eval().requires_grad_(False)
stats=json.loads((base/'dataset_statistics.json').read_text());key=next(iter(stats));net.norm_stats=stats
readers=[safe_open(d/'model.safetensors',framework='pt') for d in dirs]
with torch.no_grad():
    mapped=net.state_dict()
    for k in readers[0].keys():
        orig=readers[0].get_tensor(k)
        if k not in mapped:raise KeyError(k)
        a=[r.get_tensor(k) for r in readers]
        if not all(torch.equal(orig,z) for z in a[1:]):
            mapped[k].copy_(sum(z.float()/len(dirs) for z in a))
def mix(module,filename,head=False):
    ds=[torch.load(d/filename,weights_only=True,map_location='cpu') for d in dirs]
    result={}
    for k,w in ds[0].items():
        keep=head and ('fc2' in k or 'layer_norm2' in k or '23.' in k)
        result[k.removeprefix("module.")]=w if keep else sum(d[k].float()/len(dirs) for d in ds)
    module.load_state_dict(result);return module.eval().bfloat16().requires_grad_(False)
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
    lo=np.array(stat['q01']);hi=np.array(stat['q99']);mask=stat.get('mask',np.ones_like(lo,dtype=bool))
    return np.clip(np.where(mask,2*(x-lo)/(hi-lo+1e-8)-1,x),-1,1)
def action(task,im,wrist,st):
    processed=[]
    for img in (im,wrist):
        p=Image.fromarray(img).resize((224,224),Image.Resampling.LANCZOS)
        p=p.crop((6,6,218,218)).resize((224,224),Image.Resampling.BILINEAR)
        processed.append(image_proc(p,return_tensors='pt')['pixel_values'])
    prompt='<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat action should the robot take to '+task.lower()+'?<|im_end|>\n<|im_start|>assistant\n'
    args=tok(prompt,return_tensors='pt');pixels=torch.cat(processed,1).bfloat16()
    with torch.no_grad(): a,_=net.predict_action(**args,pixel_values=pixels,proprio=norm(st,stats[key]['proprio']),proprio_projector=prop,action_head=head,unnorm_key=key,do_sample=False)
    a[:,6]=-np.sign(2*a[:,6]-1);return a

out=root/'/workspace/workspace/outputs/vla7'/('merge_pre_'+sys.argv[1]+'.json')
rows=[]
for mode in ['cpu','tt']:
    be.enabled=mode=='tt'
    rows.append(dict(eval=mode,**evaluate(action,'libero_object')))
    out.write_text(json.dumps(rows,indent=2))
be.close()
