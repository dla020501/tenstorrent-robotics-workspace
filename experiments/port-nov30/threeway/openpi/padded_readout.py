"""Fixed-shape FP32 accelerator contractions for the exact 50-step JAX readout fixture."""
from pathlib import Path
import json,sys
import numpy as np
import torch,torch_xla
from torch_xla.debug.metrics import executed_fallback_ops
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'heads'))
from worker import mm
from hardware import attest_worker
torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
dev=torch_xla.device()
def tile(a):
 return torch.from_numpy(np.ascontiguousarray(a).copy()).to(dev)
def tree(a,axis):
 while a.shape[axis]>1:
  a=a.unflatten(axis,(a.shape[axis]//2,2))
  a=a.select(axis+1,0)+a.select(axis+1,1)
 return a
src=np.load(root/'jax-feature.npz'); x,w,b,t=[src[k] for k in ['x','w','b','target']]
n=x.shape[1]; xx=np.pad(x[0],((0,64-n),(0,0))); tt=np.pad(t[0],((0,64-n),(0,0)))
hw=root/'padded-device';hw.mkdir(exist_ok=True);attest_worker(hw)
record={'hardware':json.loads((hw/'hardware.json').read_text()),'scope':'Exact 50x1024 activation and 1024x32 FP32 kernel. Time padded to 64 with explicit mask, fixed-shape accelerator blocks of 32 weights. Manual derivatives and SGD.'}
file=root/'padded-readout.json'
try:
 record['stage']='projection'; y=mm(tile(xx),tile(w))+tile(np.broadcast_to(b,(64,32)))
 actual=y.cpu().numpy()[:n].copy()
 record['stage']='MSE and cotangent';m=np.zeros((64,32),np.float32);m[:n]=1
 delta=(y-tile(tt))*tile(m);dy=delta*(2/(n*32))
 # Return each column loss, then combine 32 values on CPU for reporting only.
 mse=float(tree(delta.square(),0).cpu().numpy().sum(dtype=np.float64)/(n*32))
 grad=[];updated=[]
 for j in range(0,w.shape[0],32):
  record['stage']='weight gradient/SGD';dw=mm(tile(xx[:,j:j+32].T),dy)
  grad.append(dw.cpu().numpy().copy());updated.append((tile(w[j:j+32])-dw*1e-5).cpu().numpy().copy())
 ref=np.load(root/'proj-cpu.npz')
 record.update(stage='complete',loss=mse,output_max_vs_author=float(np.max(abs(actual-src['y'][0]))),grad_max_vs_pinned_jax=float(np.max(abs(np.concatenate(grad)-ref['dw']))),weight_max_vs_pinned_jax=float(np.max(abs(np.concatenate(updated)-ref['w']))),fallback=executed_fallback_ops())
except Exception as exc:
 record.update(error=str(exc))
finally:file.write_text(json.dumps(record,indent=2))
