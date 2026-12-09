"""Validate all recorded mass fixtures with device-only eager and traced CRB."""
import os,sys,fcntl
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';folder=DATA/'decplm/mujoco-adaptive/crb-fp64-v1';path=folder/'native-v3.json'
 if path.exists():raise FileExistsError(path)
 p=folder/'reference.json';r=read_json(p);assert r['passed'] and closed(r['sources_sha256'])
 sources={**r['sources_sha256'],str(p):digest(p),str(Path(__file__)):digest(__file__)}
 for name in ('mujoco_crb_fp64_runtime_v2.py','kernels/mujoco_crb_fp64_reader.cpp'):
  p=ROOT/'tt_isaac'/name;sources[str(p)]=digest(p)
 report=dict(passed=False,state='running',sources_sha256=sources,records=[],physics_cpu_fallback=False,trajectory_accuracy_verified=False);device=fn=None
 with device_lock_path().open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   import torch,ttnn as tt
   from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
   from .generated_runtime import device_only
   from .mujoco_crb_fp64_runtime_v2 import FP64CRB
   assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=128*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   fn=FP64CRB(device,utils)
   def upload(x):return tt.from_torch(torch.from_numpy(x.copy()),dtype=tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=device)
   fixtures=[]
   for row in r['records']:
    with np.load(folder/row['file']) as z:v={k:z[k].copy() for k in z.files}
    fixtures.append((row,v,[upload(v[k]) for k in ('cdof','cinert')]))
   for row,v,inputs in fixtures:
    with device_only(utils):
     if fn.trace is None:fn.prepare_trace(inputs,device);fn.capture()
     out=fn(inputs)
    actual=[tt.to_torch(x).numpy().copy() for x in out]
    for a,key in zip(actual,('crb','mass')):np.testing.assert_allclose(a,v[key].astype('float32'),rtol=1e-7,atol=1e-9)
    p=folder/f"native-v3-{row['step']}.npz";np.savez_compressed(p,crb=actual[0],mass=actual[1]);sources[str(p)]=digest(p)
    report['records'].append(dict(step=row['step'],max_errors={key:float(abs(a-v[key]).max()) for a,key in zip(actual,('crb','mass'))}));print('CRB_FP64_PASS',row['step'],flush=True)
   report.update(passed=True,state='checked',environments=96,replays=fn.replays,trace_allocation_tracking=True)
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:
    if fn is not None and fn.trace is not None:tt.release_trace(device,fn.trace)
    tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})
if __name__=='__main__':main()
