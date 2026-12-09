"""Paired implicit solves with exact actuator accumulation order and sparse enumeration."""
import os,sys,fcntl,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_precision_implicit import FIELDS

def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';root=DATA/'decplm/mujoco-adaptive';folder=root/'implicit-sparse-assembly-v1';folder.mkdir(exist_ok=True);path=folder/'native.json'
 if path.exists():raise FileExistsError(path)
 p=root/'batch16-com-inertia-v1/audit.json';proof=read_json(p);assert proof['passed'] and closed(proof['sources_sha256']);hashes={**proof['sources_sha256'],str(p):digest(p)}
 for name in ('mujoco_implicit_sparse_assembly_native_v1.py','mujoco_implicit_sparse_assembly_runtime_v1.py','kernels/mujoco_implicit_sparse_assembly_reader_v1.cpp','kernels/mujoco_implicit_sparse_assembly_v1.hpp'):
  p=ROOT/'tt_isaac'/name;hashes[str(p)]=digest(p)
 source=root/'precision-implicit-v1';p=source/'metadata.npz';hashes[str(p)]=digest(p)
 with np.load(p) as z:metadata=z['real'].copy()
 cases=[]
 for i in range(92):
  p=source/f'case-{i}.npz';hashes[str(p)]=digest(p)
  with np.load(p) as z:cases.append([z[k].copy() for k in FIELDS])
 fixtures=[];labels=[]
 for start in range(0,92,16):fixtures.append([np.stack([cases[(start+i)%92][k] for i in range(16)]) for k in range(4)]);labels.append(f'physical-{start}')
 rng=np.random.default_rng(619)
 for name in ('dense-moment','mixed-sparse','zero-moment','mass-nan','moment-inf','smooth-nan','constraint-inf','singular','recovery'):
  batch=[x.copy() for x in fixtures[0]]
  if name=='dense-moment':batch[1]=rng.uniform(-.1,.1,batch[1].shape).astype(np.float32)
  elif name=='mixed-sparse':batch[1]=rng.uniform(-.1,.1,batch[1].shape).astype(np.float32);batch[1][rng.random(batch[1].shape)<.9]=0
  elif name=='zero-moment':batch[1].fill(0)
  elif name=='mass-nan':batch[0][1,0,0]=np.nan
  elif name=='moment-inf':batch[1][1,0,0]=np.inf
  elif name=='smooth-nan':batch[2][1,0]=np.nan
  elif name=='constraint-inf':batch[3][1,0]=np.inf
  elif name=='singular':batch[0][1].fill(0);batch[1][1].fill(0)
  fixtures.append(batch);labels.append(name)
 report=dict(passed=False,state='running',sources_sha256=hashes,records=[],physics_cpu_fallback=False,trace_captured=False,scope='Paired eager stage timings include output status readback as original runtime; raw FP64, FP32 and status strict-byte comparisons. No full-world acceleration claim.');device=None;samples={'baseline':[],'candidate':[]}
 with device_lock_path().open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   import torch,ttnn as tt
   from .generated_runtime import device_only
   from .mujoco_batch_implicit_runtime import DeviceBatchImplicit as Baseline
   from .mujoco_implicit_sparse_assembly_runtime_v1 import DeviceBatchImplicit as Candidate
   torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
   device=utils.DeviceGetter.get_device((1,1),fabric_config=tt.FabricConfig.DISABLED)
   runtimes=[Baseline(device,utils,metadata,16),Candidate(device,utils,metadata,16)]
   batches=[[tt.from_torch(torch.from_numpy(x.copy()),dtype=tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=device) for x in batch] for batch in fixtures]
   for runtime in runtimes:
    with device_only(utils,allow_control_vector=16):runtime(*batches[0])
   for label,batch in zip(labels,batches):
    arrays=[None,None];rejected=[False,False]
    for repeat in range(3):
     for index in ([0,1] if repeat%2==0 else [1,0]):
      runtime=runtimes[index];tt.synchronize_device(device);start=time.perf_counter()
      try:
       with device_only(utils,allow_control_vector=16):runtime(*batch)
      except ValueError as error:
       if 'Invalid batch implicit system' not in str(error):raise
       rejected[index]=True
      tt.synchronize_device(device);samples[['baseline','candidate'][index]].append(time.perf_counter()-start)
      arrays[index]=[tt.to_torch(x).numpy().copy() for x in (runtime.raw,runtime.output,runtime.status)]
     assert rejected[0]==rejected[1]
     assert all(x.tobytes()==y.tobytes() for x,y in zip(*arrays)),(label,repeat)
    dest=folder/f'{label}.npz';np.savez_compressed(dest,**{f'{which}_{i}':v for which,values in zip(('baseline','candidate'),arrays) for i,v in enumerate(values)});hashes[str(dest)]=digest(dest)
    report['records'].append(dict(label=label,bit_exact=True,rejected=rejected));print('IMPLICIT_SPARSE_PASS',label,flush=True)
   report.update(passed=True,state='checked',environments=16*len(fixtures),samples=samples,mean_seconds={k:float(np.mean(v)) for k,v in samples.items()},physical_mean_seconds={k:float(np.mean(v[:18])) for k,v in samples.items()})
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})
if __name__=='__main__':main()
