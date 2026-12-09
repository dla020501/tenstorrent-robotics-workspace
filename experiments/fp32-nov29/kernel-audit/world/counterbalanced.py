"""Compare original LayerNorm/Mish/SimNorm with centered FP32 algebra on identical first-layer activations."""
import torch,torch.nn.functional as F,torch_xla,json,os,sys
from pathlib import Path
from types import SimpleNamespace
from torch_xla.core import xla_model as xm
from torch_xla.debug.metrics import executed_fallback_ops
base=Path(__file__).parent;sys.path.insert(0,'/workspace/workspace/humanoid-bench/tdmpc2')
from tdmpc2.common.layers import mlp,SimNorm
torch.set_num_threads(1);torch.manual_seed(1729);d=torch_xla.device();torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
mod=mlp(38,[64,64],32,act=SimNorm(SimpleNamespace(simnorm_dim=8)))
z=torch.randn(32,32);a=torch.randn(3,32,6);v=F.linear(torch.cat([z,a[0]],dim=-1),mod[0].weight,mod[0].bias).detach()
def pairs(x):
 while x.shape[-1]>1:
  x=x.reshape(*x.shape[:-1],x.shape[-1]//2,2);x=x[...,0]+x[...,1]
 return x
def wrapped(x):
 avg=pairs(x)/64;center=x-avg;var=pairs(center*center)/64
 return center*torch.rsqrt(var+1e-5)
r={}
def go(n,fn,y,fnref=None):
 xc=v.clone().requires_grad_();xt=v.to(d).requires_grad_();yc=(fnref or fn)(xc);yt=fn(xt)
 gradc=torch.autograd.grad(yc,xc,y)[0];gradt=torch.autograd.grad(yt,xt,y.to(d))[0]
 hlo=xm.get_stablehlo([yt,gradt]);(base/('control_'+n+'.mlir')).write_text(hlo)
 vals={}
 for k,c,t in [('forward',yc,yt),('backward',gradc,gradt)]:
  c,t=c.detach(),t.detach().cpu();delta=(c-t).abs();fin=delta.isfinite();m=delta[fin].max() if fin.any() else None
  vals[k]=dict(total=t.numel(),cpu_nonfinite=(~c.isfinite()).sum().item(),tt_nonfinite=(~t.isfinite()).sum().item(),fp32_mae_finite=(((delta[fin]/m).mean()*m).item() if m is not None and m>0 else (0. if m is not None else None)),fp32_max_finite=m.item() if m is not None else None)
 r[n]=vals;r['fallback']=executed_fallback_ops();(base/'order-control.json').write_text(json.dumps(r,indent=2,allow_nan=False));print(n,vals,flush=True)
y=torch.randn_like(v)/1024

for width in (64,):
 grad_y=y
 for idx,requires in enumerate((True,False,False,True)):
    def norm_aff(x):
        w=mod[0].ln.weight.detach().to(x.device).requires_grad_(requires);b=mod[0].ln.bias.detach().to(x.device).requires_grad_(requires)
        return F.layer_norm(x,(64,),w,b)
    go('counterbalanced_'+str(idx)+'_'+str(requires),norm_aff,grad_y)
 go('postaffine_centered',lambda x:wrapped(x)*mod[0].ln.weight.to(x.device)+mod[0].ln.bias.to(x.device),grad_y,lambda x:mod[0].ln(x))
