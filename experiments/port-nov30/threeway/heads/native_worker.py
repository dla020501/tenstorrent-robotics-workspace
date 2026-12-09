from multiprocessing.connection import Listener
import os,sys,json
from pathlib import Path
import torch,torch_xla
from torch_xla.debug.metrics import executed_fallback_ops
run=Path(sys.argv[2])
sys.path.insert(0,str(run.parents[2]/'demo'))
from hardware import attest_worker
dev=torch_xla.device()
layer=torch.nn.Linear(896,7);layer.load_state_dict(torch.load(run/'head.pt',weights_only=True));layer=layer.eval().to(dev)
n=0
with Listener(sys.argv[1]) as s,s.accept() as c,torch.no_grad():
 while True:
  x=c.recv()
  if x is None:break
  y=layer(torch.from_numpy(x).to(dev)).cpu();n+=1
  attest_worker(run)
  c.send(y.numpy())
(run/'native.json').write_text(json.dumps(dict(calls=n,hardware=json.loads((run/'hardware.json').read_text()),fallback=executed_fallback_ops(),torch=torch.__version__,dtype='float32',math='unmodified torch.nn.Linear'),indent=2))
