"""Run one actual model layer and one derivative per invocation to isolate the runtime failing graph."""
from pathlib import Path
import argparse,json,hashlib,time
import torch,torch_xla
import torch.nn.functional as F
from torch_xla.core import xla_model as xm
from torch_xla.debug.metrics import executed_fallback_ops
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('index',type=int);p.add_argument('arm',choices=['forward','dx','dw','db','patch_dx','patch_dw']);opt=p.parse_args()
layer=json.loads((R/'layers.json').read_text())['order'][opt.index]
m=torch.load(R/'inputs'/(layer['name']+'.pt'),weights_only=True)
def fn(d,arm):
 x,w,g=[m[k].to(d) for k in ['x','w','dy']]
 w.requires_grad_(arm in ['dw','patch_dw']);x.requires_grad_(arm in ['dx','patch_dx']);b=None if m['b'] is None else m['b'].to(d).requires_grad_(arm=='db')
 if arm in ('patch_dw','patch_dx'):
  from act_conv import ConvPatchGrad
  y=ConvPatchGrad.apply(x,w,b,m['stride'],m['pad'])
 else:y=F.conv2d(x,w,b,m['stride'],m['pad'],m['dilation'],m['groups'])
 return y if arm=='forward' else torch.autograd.grad(y,{'dx':x,'dw':w,'db':b,'patch_dw':w,'patch_dx':x}[arm],g)[0]
def stats(g,s):
 a=s.float();b=g.float();e=(b-a).flatten();den=b.norm()
 return dict(shape=list(a.shape),dtype=str(a.dtype),finite=bool(a.isfinite().all()),mae=float(e.abs().mean()),max_abs=float(e.abs().max()),relative_l2=float(e.norm()/den) if den else None,reference_max=float(b.abs().max()),pcc=float(torch.corrcoef(torch.stack([a.flatten(),b.flatten()]))[0,1]) if a.numel()>1 else None)
torch.set_num_threads(2);torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'});dev=torch_xla.device()
assert torch_xla.runtime.device_type()=='TT'
tag=f'{opt.index:02d}_{opt.arm}';path=R/'traces'/(tag+'.json')
gold=fn('cpu',opt.arm.replace('patch_',''));r=dict(index=opt.index,layer=layer['name'],arm=opt.arm,geometry=layer,cpu={'finite':bool(gold.isfinite().all()),'l2':float(gold.detach().norm())})
try:
 start=time.monotonic();res=fn(dev,opt.arm);hlo=xm.get_stablehlo([res]);(R/'traces'/(tag+'.mlir')).write_text(hlo);r['convolution_hlo']=[s.strip() for s in hlo.splitlines() if 'stablehlo.convolution' in s];path.write_text(json.dumps(r,indent=2)+'\n');host=res.detach().cpu();r.update(success=True,seconds=time.monotonic()-start,metrics=stats(gold.detach(),host))
except Exception as e:r.update(success=False,error=repr(e))
r['framework_fallback']=executed_fallback_ops();path.write_text(json.dumps(r,indent=2)+'\n');print('RESULT',tag,r.get('success'),r.get('metrics'),r.get('error'),flush=True)
