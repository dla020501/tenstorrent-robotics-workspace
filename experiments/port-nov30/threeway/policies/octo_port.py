"""Fully device-side FP32 denoiser port of the original Flax ScoreActor for the same saved supervision."""
from pathlib import Path
import os,json,hashlib
import numpy as np
import torch,torch_xla
from torch.nn import functional as F
from torch_xla.core import xla_model as xm
from torch_xla.debug.metrics import executed_fallback_ops
from linkcheck import check
D=Path(__file__).resolve().parent
torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
d=torch_xla.device();raw=np.load(D/'fixtures/octo-score.npz')
p={k:torch.from_numpy(raw[k].copy()).to(d) for k in raw.files}
import sys
full='full' in sys.argv
if full:
    h=torch.tensor(np.load(D/'work/octo-full-ref.npz')['embedding'].reshape(2,384)).to(d)
    p['condition']=h
    for k in ['time','noise','noisy']:p[k]=p[k].repeat(2,1)

def sumtree(x,axis):
    v=x.movedim(axis,-1);n=v.size(-1);m=1<<(n-1).bit_length()
    if m!=n:v=F.pad(v,(0,m-n))
    while v.shape[-1]>1:v=v[...,::2]+v[...,1::2]
    return v.squeeze(-1)
def mm(a,b):return sumtree(a[:,:,None]*b[None,:,:],1)
def dense(x,key):return mm(x,p[key+'__kernel'])+p[key+'__bias']
def silu(x):return x*torch.sigmoid(x)
t_ff=(2*torch.pi)*mm(p['time'],p['time_preprocess__kernel'].T)
x=torch.cat([t_ff.cos(),t_ff.sin()],-1)
x=dense(silu(dense(x,'cond_encoder__Dense_0')),'cond_encoder__Dense_1')
x=dense(torch.cat([x,p['condition'],p['noisy']],-1),'reverse_network__Dense_0')
for i in range(3):
 k='reverse_network__MLPResNetBlock_'+str(i)
 mu=sumtree(x,1)[:,None]/256;center=x-mu
 v=sumtree(center*center,1)[:,None]/256
 y=center*torch.rsqrt(v+1.e-6)*p[k+'__LayerNorm_0__scale']+p[k+'__LayerNorm_0__bias']
 x=x+dense(silu(dense(y,k+'__Dense_0')),k+'__Dense_1')
x=silu(x);pred=dense(x,'reverse_network__Dense_1');err=pred-p['noise']
loss=sumtree(err[-1:].reshape(1,28)**2,1).reshape(())/28
grad=mm(x[-1:].T,(np.float32(2/28)*err[-1:]));w=p['reverse_network__Dense_1__kernel']-np.float32(.0001)*grad
hlo=xm.get_stablehlo([loss,pred,grad,w]);assert all(q not in hlo for q in ('stablehlo.dot','bf16','xf16'))
if full:
    (D/'results/octo-full-port.mlir').write_text(hlo)
    pr=pred.cpu().numpy().reshape(1,2,28);ref=np.load(D/'work/octo-full-ref.npz')['prediction']
    report=dict(model='Octo-Small',arm='partial port',status='completed',scope='Full original CPU JAX transformer output from same real images and sentence reused; all ScoreActor layers run with the new FP32 port on TT-XLA. CPU encoder and NPU decoder, fixed denoising step, no full hardware rollout.',loss=float(loss.cpu()),error={'prediction':{'max':float(np.abs(pr-ref).max()),'mae':float(np.abs(pr-ref).mean())}},pcie=check(),fallback=executed_fallback_ops())
    (D/'results/octo-full-port.json').write_text(json.dumps(report,indent=2));print(report);raise SystemExit
(D/'results/octo-port.mlir').write_text(hlo)
ref=np.load(D/'work/octo-jax-reference.npz');report={}
for k,v in [('loss',loss),('forward',pred),('gradient',grad),('weight_after',w)]:
 a=v.cpu().numpy();base=ref[k];delta=a-base
 report[k]={'max':float(np.max(np.abs(delta))),'mae':float(np.mean(np.abs(delta))),'nonfinite':int((~np.isfinite(a)).sum())}
r=dict(model='Octo-Small',arm='ported',status='completed',scope='Full real-checkpoint DDPM ScoreActor including 3 residual blocks, FP32 pairwise centered LayerNorm and FP32 contractions, SGD updates the final projection. Same real vision-language input captured on frozen original-weight GGUF and same noise/action target as upstream Flax baseline.',error=report,loss=float(loss.cpu()),fallback=executed_fallback_ops(),pcie=check())
(D/'results/octo-port.json').write_text(json.dumps(r,indent=2,allow_nan=False));print(r)
