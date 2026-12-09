"""Serve the original Flax projection or the explicit high-fidelity contraction for openpi closed-loop evaluation."""
import os,sys,json
from pathlib import Path
from multiprocessing.connection import Listener
import numpy as np
root=Path(__file__).parent;arm,socket,run=sys.argv[1:];run=Path(run)
sys.path.insert(0,str(root.parent/'heads'));from hardware import attest_worker
z=np.load(root/'proj-cpu.npz');w=z['w'];b=z['b'];count=0
if arm=='native':
 import jax,jax.numpy as jnp
 from flax import nnx
 dev=jax.devices('tt')[0];wt,bi=jax.device_put(w,dev),jax.device_put(b,dev)
 @jax.jit
 def apply(x):
  linear=nnx.Linear(1024,32,kernel_init=lambda *a,**k:wt,bias_init=lambda *a,**k:bi,rngs=nnx.Rngs(0))
  return linear(x)
 def project(x):return np.asarray(apply(jax.device_put(x,dev)))
else:
 import torch,torch_xla
 from worker import mm
 from torch_xla.debug.metrics import executed_fallback_ops
 torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
 dev=torch_xla.device();wt=torch.from_numpy(w.copy()).to(dev);bi=torch.from_numpy(np.broadcast_to(b,(64,32)).copy()).to(dev)
 def project(x):
  xx=np.pad(x[0],((0,64-x.shape[1]),(0,0)))
  return (mm(torch.from_numpy(xx.copy()).to(dev),wt)+bi).cpu().numpy()[None,:x.shape[1]].copy()
with Listener(socket) as listen,listen.accept() as c:
 while True:
  req=c.recv()
  if req is None:break
  y=project(req);attest_worker(run);count+=1
  (run/'device.json').write_text(json.dumps(dict(calls=count,hardware=json.loads((run/'hardware.json').read_text()),fallback=executed_fallback_ops() if arm=='port' else None)))
  c.send(y)
