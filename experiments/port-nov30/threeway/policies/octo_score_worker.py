"""Persistent FP32 Blackhole denoising expert for Octo. CPU JAX holds all random draws and DDPM updates."""
from pathlib import Path
from multiprocessing.connection import Client
import os,sys,json,numpy as np,torch,torch_xla
from torch.nn import functional as F
from torch_xla.core import xla_model as xm
from torch_xla.debug.metrics import executed_fallback_ops
from linkcheck import check
D=Path(__file__).resolve().parent
alldata=np.load(D/'fixtures/octo-score.npz');torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'});d=torch_xla.device()
p={k:torch.from_numpy(alldata[k].copy()).to(d) for k in alldata.files if '__' in k}
def pairwise(v,dim):
 v=v.movedim(dim,-1);n=v.shape[-1];m=1<<(n-1).bit_length()
 if m!=n:v=F.pad(v,(0,m-n))
 while v.shape[-1]>1:v=v[...,::2]+v[...,1::2]
 return v.squeeze(-1)
def mm(x,y):return pairwise(x[:,:,None]*y[None,:,:],1)
def dense(x,s):return mm(x,p[s+'__kernel'])+p[s+'__bias']
def silu(x):return x*torch.sigmoid(x)
def val(e,t,xt):
 tf=(2*torch.pi)*mm(t,p['time_preprocess__kernel'].T);h=dense(silu(dense(torch.cat((tf.cos(),tf.sin()),-1),'cond_encoder__Dense_0')),'cond_encoder__Dense_1');x=dense(torch.cat((h,e,xt),-1),'reverse_network__Dense_0')
 for i in range(3):
  k='reverse_network__MLPResNetBlock_'+str(i);center=x-pairwise(x,1)[:,None]/256;v=pairwise(center*center,1)[:,None]/256;y=center*torch.rsqrt(v+1.e-6)*p[k+'__LayerNorm_0__scale']+p[k+'__LayerNorm_0__bias'];x=x+dense(silu(dense(y,k+'__Dense_0')),k+'__Dense_1')
 return dense(silu(x),'reverse_network__Dense_1')
with Client(sys.argv[1]) as conn:
 n=0
 while True:
  msg=conn.recv()
  if msg is None:break
  e,t,xt=[torch.from_numpy(np.asarray(v,dtype=np.float32).copy().reshape(2,-1)).to(d) for v in msg];z=val(e,t,xt)
  if n==0:
   hlo=xm.get_stablehlo([z]);assert not any(s in hlo for s in ('stablehlo.dot','bf16','xf16'));(D/'results/octo-rollout-score.mlir').write_text(hlo)
  res=z.cpu().numpy().reshape(1,2,28);n+=1
  if n==1 or n%20==0:(D/'results/octo-rollout-score-device.json').write_text(json.dumps({'score_calls':n,'pcie':check(),'fallback':executed_fallback_ops()},indent=2))
  conn.send(res)
