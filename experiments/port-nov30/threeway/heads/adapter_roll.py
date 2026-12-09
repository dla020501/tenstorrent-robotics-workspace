"""Compare author layer, unchanged XLA layer, previously ported layer and its CPU arithmetic control."""
from pathlib import Path
import hashlib,json,os,sys
from multiprocessing.connection import Client
import subprocess,tempfile,time
import numpy as np
import torch
from torch import nn
target=Path(__file__).resolve().parent
demo=target.parents[1]/'demo'
sys.path.insert(0,str(demo))
arm=sys.argv[1]
# Load the public prismatic network with the same frozen cameras, prompt and checkpoint as the earlier trials.
# Keep the original class/methods and all original layers for the CPU arm.
model_source=demo/'adapter_extended.py'
template=model_source.read_text().split("p=next(Path('/data/libero")[0]
top,tail=template.split('class Dense(TTLinear):',1)
action_code='def norm('+tail.split('def norm(',1)[1]
ctx={'__file__':str(model_source)}
exec(compile(top+'\n'+action_code,str(model_source),'exec'),ctx)
head=ctx['head'];layer=head.model.fc2;backend=ctx['be'];assert type(layer) is nn.Linear
weights=torch.load(demo/'results/adapter-extended-weights.pt',weights_only=True)['after']
with torch.no_grad():layer.weight.copy_(weights[0]);layer.bias.copy_(weights[1])
sha=hashlib.sha256(torch.cat([p.detach().reshape(-1) for p in layer.parameters()]).numpy().tobytes()).hexdigest()
assert sha=='e27adc9d5b5b9ea54554355c0481f0d4fd82ebc496ed7408e2cc8f8a12a71ab6'
run=Path(os.environ['FP32_RUN']);run.mkdir(exist_ok=True)
if arm in ('native-tt','skill-tt'):ctx['select_device']()
if arm=='native-tt':
 env=dict(os.environ);[env.pop(k,None) for k in ['PYTHONPATH','LD_LIBRARY_PATH','TT_METAL_HOME','TT_METAL_RUNTIME_ROOT']]
 env.update(PJRT_DEVICE='TT',XLA_STABLEHLO_COMPILE='1')
 sockdir=tempfile.TemporaryDirectory();sock=sockdir.name+'/s'
 torch.save(layer.state_dict(),run/'head.pt')
 log=(run/'native-worker.log').open('w')
 proc=subprocess.Popen(['/opt/venvs/forge/bin/python','-u',str(target/'native_worker.py'),sock,str(run)],env=env,stdout=log,stderr=log)
 while not Path(sock).exists():
  if proc.poll() is not None:raise RuntimeError('native worker stopped')
  time.sleep(.1)
 conn=Client(sock)
 class NativeOnTT(nn.Module):
  def forward(self,x):
   conn.send(x.detach().float().contiguous().numpy())
   return torch.from_numpy(conn.recv()).to(x.dtype)
 head.model.fc2=NativeOnTT()
elif arm=='skill-tt':
 head.model.fc2=ctx['TTLinear'](layer,backend)
elif arm=='cpu-tree':
 def tree(x):
  w,b=weights
  padded=torch.nn.functional.pad(x,(0,1024-x.shape[-1])).reshape(-1,1024)
  v=padded[:,:,None]*torch.nn.functional.pad(w,(0,1024-w.size(-1))).T[None]
  while v.shape[1]>1:
   v=v.reshape(v.shape[0],v.shape[1]//2,2,v.shape[-1]);v=v[:,:,0]+v[:,:,1]
  return (v[:,0]+b).reshape(*x.shape[:-1],7)
 class Tree(nn.Module):
  def forward(self,x):return tree(x)
 head.model.fc2=Tree()
else:assert arm=='author-cpu' and type(head.model.fc2) is nn.Linear
os.environ['INIT_ID']='0';os.environ['REPLAY_SERIES']='threeway-'+arm
# Same simulator code, outputs isolated from earlier published evidence.
envpath=target/'sim_eval.py'
senv={'__file__':str(envpath)};exec(compile(envpath.read_text(),str(envpath),'exec'),senv)
row=senv['evaluate'](ctx['action'],'libero_object')
row.update(arm=arm,weight_sha256=sha,scope='VLA-Adapter Object-Pro, authors model and head, with only its final 896→7 linear routed to the selected implementation. All other code runs on CPU; matched checkpoint after 96 head updates.',native_layer='torch.nn.Linear(896,7)',torch_version=torch.__version__)
if arm=='native-tt':
 conn.send(None);proc.wait();conn.close();row['device']=json.loads((run/'native.json').read_text())
elif arm=='skill-tt':
 row['device']=json.loads((run/'hardware.json').read_text());row['worker']=json.loads((run/'worker.json').read_text());ctx['release_device'](backend)
(target/(arm+'.json')).write_text(json.dumps(row,indent=2))
print(arm,row['success'],row['steps'],flush=True)
