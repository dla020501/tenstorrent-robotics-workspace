import os,sys,json
from pathlib import Path
import numpy as np,torch,h5py
from PIL import Image
from torch import nn
import torch.nn.functional as F
from tt_smolvla.tt_backend import TTBackend,TTLinear
from sim_eval import evaluate
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'src/openvla/prismatic/extern'))
from hf.modeling_prismatic import OpenVLAForActionPrediction,OpenVLAConfig
from hf.processing_prismatic import PrismaticImageProcessor
from transformers import AutoTokenizer
torch.set_num_threads(5); base=next((root/'downloads').glob('openvla-7b*'))
m=OpenVLAForActionPrediction.from_pretrained(base,config=OpenVLAConfig.from_pretrained(base),torch_dtype=torch.bfloat16,attn_implementation='eager',low_cpu_mem_usage=True).eval().requires_grad_(False)
token=AutoTokenizer.from_pretrained(base)
processor=PrismaticImageProcessor.from_pretrained(base)
be=TTBackend(device_ids=[0])
class SplitHead(nn.Module):
    def __init__(self,head):
        super().__init__()
        self.full=head
        active=nn.Linear(4096,256,bias=False)
        active.weight=nn.Parameter(head.weight[31744:32000].float().clone())
        self.active=TTLinear(active,be)
    def forward(self,h):
        orig=self.full(h)
        y=self.active(h.float())
        return torch.cat((orig[...,:31744].float(),y,orig[...,32000:].float()),dim=-1)
head=SplitHead(m.language_model.lm_head)
m.language_model.lm_head=head
w=head.active.weight; initial=w.detach().clone()
def encode(task,im):
    image=Image.fromarray(im).resize((224,224),Image.Resampling.LANCZOS)
    margin=(224-round(224*.9**.5))//2
    image=image.crop((margin,margin,224-margin,224-margin)).resize((224,224),Image.Resampling.BILINEAR)
    ids=token('In: What action should the robot take to '+task.lower()+'?\nOut:',return_tensors='pt').input_ids
    if ids[0,-1]!=29871:ids=torch.cat([ids,torch.tensor([[29871]])],dim=1)
    pix=processor(image,return_tensors='pt')['pixel_values'].to(torch.bfloat16)
    return ids,pix
def action(task,im,im2,state):
    ids,pix=encode(task,im)
    with torch.no_grad(): a=m.predict_action(input_ids=ids,pixel_values=pix,unnorm_key='libero_spatial',do_sample=False)
    a[6]=-np.sign(2*a[6]-1)
    return a[None,:].astype('float32')
fpath=next(Path('/data/libero/libero_spatial').glob('*between*ramekin*'))
task=fpath.stem.removesuffix('_demo').replace('_',' ')
stat=m.get_action_stats('libero_spatial')
lo=np.array(stat['q01']);hi=np.array(stat['q99']); mask=np.array(stat.get('mask',[True]*7))
def loss(d,t):
    ids,pix=encode(task,d['obs/agentview_rgb'][t][::-1,::-1])
    a=d['actions'][t+1].copy()
    a[6]=(1-a[6])/2
    norm=np.where(mask,2*(a-lo)/(hi-lo+1e-8)-1,a)
    target=torch.from_numpy(32000-np.digitize(np.clip(norm,-1,1),m.bins)).long()[None]
    ids=torch.cat([ids,target],dim=1)
    logits=m(input_ids=ids,pixel_values=pix,use_cache=False).logits[:,-8:-1]
    return F.cross_entropy(logits.reshape(7,-1),target.reshape(7))
out=Path('/workspace/workspace/outputs/vla7')/('openvla_'+os.environ['VLA_ARM']+'.json')
res={'trainable_parameters':w.numel(),'scope':'action-token rows 31744:32000 of language head','training':{},'rollouts':[]}
trained={};before={}
with h5py.File(fpath) as f:
    for k in ('cpu','tt'):
        be.enabled=k=='tt'
        with torch.no_grad():w.copy_(initial)
        d=f['data/demo_8'];v=f['data/demo_11']
        im=v['obs/agentview_rgb'][32][::-1,::-1];before[k]=action(task,im,None,None)
        with torch.no_grad():v0=loss(v,32).item()
        l=loss(d,24);l.backward();g=w.grad.detach().norm().item()
        with torch.no_grad():
            w.add_(w.grad,alpha=-0.0001);w.grad=None
            tr=loss(d,24).item();va=loss(v,32).item()
        trained[k]=w.detach().clone()
        res['training'][k]=dict(before=l.item(),after=tr,validation_before=v0,validation_after=va,gradient_norm=g)
        print(k,res['training'][k],flush=True);out.write_text(json.dumps(res,indent=2))
res['same_weights']={'cpu':before['cpu'].tolist(),'tt':before['tt'].tolist(),'mae6':float(abs(before['cpu'][:,:6]-before['tt'][:,:6]).mean())}
res['trained_max_parameter_difference']=float((trained['cpu']-trained['tt']).abs().max())
res['tt_op_counts_after_training']=dict(be.counts)
out.write_text(json.dumps(res,indent=2))
for tr,ev in [tuple(os.environ['VLA_ARM'].split('_'))]:
    be.enabled=ev=='tt'
    with torch.no_grad():w.copy_(trained[tr])
    row=evaluate(action,'libero_spatial')
    res['rollouts'].append(dict(train=tr,eval=ev,**row));out.write_text(json.dumps(res,indent=2));print(res['rollouts'][-1])
be.close()
