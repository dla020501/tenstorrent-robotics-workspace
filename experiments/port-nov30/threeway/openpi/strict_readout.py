"""FP32 Blackhole port of pi0's JAX readout applied to the exact activation/weights from the author's full forward."""
from pathlib import Path
import json,sys
import numpy as np,torch,torch_xla
from torch_xla.debug.metrics import executed_fallback_ops
root=Path(__file__).parent;sys.path.insert(0,str(root.parent/'heads'))
from worker import mm
from hardware import attest_worker
def psum(x,axis):
 x=x.movedim(axis,-1);n=x.shape[-1];x=torch.nn.functional.pad(x,(0,(1<<(n-1).bit_length())-n))
 while x.size(-1)>1:
  x=x.reshape(*x.shape[:-1],-1,2);x=x[...,0]+x[...,1]
 return x[...,0]
torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
device=torch_xla.device()
src=np.load(root/'jax-feature.npz')
x,w,b,target=[torch.from_numpy(src[k].copy()).to(device) for k in ['x','w','b','target']]
x=x[0];target=target[0];y=mm(x,w)+b;delta=y-target
loss=psum(delta.square().view(-1),0)/delta.numel();dy=delta*(2./delta.numel())
dw=mm(x.T,dy);db=psum(dy,0);after=w-1e-5*dw
out,g,w1,m=[v.cpu().numpy() for v in (y,dw,after,loss)]
ref=np.load(root/'proj-cpu.npz')
hw=root/'strict-device';hw.mkdir(exist_ok=True);attest_worker(hw)
record=dict(stage='complete',scope='Ported PyTorch/XLA FP32 pairwise contraction and gradients + SGD. Same 50×1024 upstream JAX activation, 1024×32 kernel, bias, 50×32 target as every JAX readout arm.',loss=float(m),output_max_vs_author=float(np.max(abs(out-src['y'][0]))),gradient_max_vs_pinned_jax=float(np.max(abs(g-ref['dw']))),weights_max_vs_pinned_jax=float(np.max(abs(w1-ref['w']))),fallback=executed_fallback_ops(),hardware=json.loads((hw/'hardware.json').read_text()))
(root/'strict-readout.json').write_text(json.dumps(record,indent=2));print(record)
