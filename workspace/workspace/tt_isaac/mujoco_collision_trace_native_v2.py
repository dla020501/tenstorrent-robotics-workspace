"""All57 raw collision providers and assembled outputs versus unchanged baseline."""
import fcntl,os,sys,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';root=DATA/'decplm/mujoco-adaptive';folder=root/'collision-trace-v2';folder.mkdir(exist_ok=True);path=folder/'native.json'
 if path.exists():raise FileExistsError(path)
 p=root/'batch16-ancestry-v1/audit.json';proof=read_json(p);assert proof['passed'] and closed(proof['sources_sha256']);hashes={**proof['sources_sha256'],str(p):digest(p)}
 for name in ('mujoco_collision_trace_runtime_v1.py','mujoco_collision_trace_native_v2.py','mujoco_collision_raw_runtime_v1.py','mujoco_batch_cad_runtime.py','mujoco_batch_legacy_runtime.py','mujoco_batch_sphere_runtime.py'):
  p=ROOT/'tt_isaac'/name;hashes[str(p)]=digest(p)
 ref=read_json(DATA/'decplm/mujoco-broadphase/fused-v1/reference.json');fixtures=[]
 for start in (0,128,256):
  values=[]
  for c in ref['cases'][start:start+16]:
   assert digest(c['file'])==c['sha256'];hashes[c['file']]=c['sha256']
   with np.load(c['file']) as z:values.append((z['geom_xpos'].copy(),z['geom_xmat'].copy()))
  fixtures.append([np.stack(v) for v in zip(*values)])
 report=dict(passed=False,state='running',sources_sha256=hashes,records=[],physics_cpu_fallback=False,trace_allocation_tracking=True);device=traced=None
 with device_lock_path().open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   import torch,ttnn as tt
   from .generated_runtime import device_only
   from .mujoco_batch_collision_runtime_v5 import BatchCollision
   from .mujoco_collision_raw_runtime_v1 import RawProvider
   torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=1024*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   upload=lambda x:tt.from_torch(torch.from_numpy(x.copy()),dtype=tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=device)
   runtime=BatchCollision(device,utils,16);original=dict(runtime.providers);raw={k:RawProvider(v) for k,v in original.items()};assert len(raw)==57
   from .mujoco_collision_trace_runtime_v1 import TracedCollision
   from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
   assert TRACE_ALLOC_TRACKING
   batches=[[upload(v) for v in fixture] for fixture in fixtures]
   traced=TracedCollision(runtime);traced_providers=dict(runtime.providers)
   invalid_batches=[]
   for field in (0,1):
    invalid=[v.copy() for v in fixtures[-1]];invalid[field][-1].flat[-1]=np.nan if field==0 else np.inf
    invalid_batches.append([upload(v) for v in invalid])
   with device_only(utils,allow_control_vector=2960):
    for args in batches:
     for provider in original.values():provider(*args)
     runtime.providers=original;traced(*args)
     runtime.providers=traced_providers;traced(*args)
    traced.copy_inputs(batches[0]);traced.capture()
   for index,fixture in enumerate(fixtures):
    args=batches[index];records=[]
    with device_only(utils):traced.copy_inputs(args)
    for name,provider in original.items():
     with device_only(utils):provider(*args)
     expected=[tt.to_torch(v).numpy().copy() for v in provider.outputs]
     with device_only(utils):traced_providers[name](*traced.inputs)
     actual=[tt.to_torch(v).numpy().copy() for v in provider.outputs]
     assert all(x.tobytes()==y.tobytes() for x,y in zip(expected,actual)),(index,name)
     records.append(name)
    snapshots=[];times=[]
    for providers in (original,traced_providers):
     runtime.providers=providers
     with device_only(utils,allow_control_vector=2960):
      begin=time.perf_counter();out,flags,active=traced(*args);tt.synchronize_device(device);times.append(time.perf_counter()-begin)
     snapshots.append([*[tt.to_torch(v).numpy().copy() for v in out],np.asarray(flags),np.asarray(active),tt.to_torch(runtime.status).numpy().copy()])
    assert all(x.tobytes()==y.tobytes() for x,y in zip(*snapshots))
    report['records'].append(dict(fixture=index,providers=records,all_raw_outputs_bit_exact=True,assembled_bit_exact=True,diagnostic_seconds=times));print('RAW_COLLISION_PASS',index,times,flush=True)
   runtime.providers=traced_providers
   for field in (0,1):
    args=invalid_batches[field]
    try:
     with device_only(utils,allow_control_vector=2960):traced(*args)
    except FloatingPointError as error:assert str(error)=='Invalid broadphase geometry'
    else:raise AssertionError('Nonfinite geometry accepted')
   with device_only(utils,allow_control_vector=2960):out,flags,active=traced(*batches[-1])
   recovered=[*[tt.to_torch(v).numpy().copy() for v in out],np.asarray(flags),np.asarray(active),tt.to_torch(runtime.status).numpy().copy()]
   assert all(x.tobytes()==y.tobytes() for x,y in zip(recovered,snapshots[-1]))
   report.update(nonfinite_rejected_and_recovered=True,replay_counts=[p.replays for p in traced.programs],passed=True,state='checked',providers=57,environments=48,scope='All raw geometry and diagnostic outputs on three16-environment pose batches, and assembled contact/routing/status parity. Timing is diagnostic, not matched throughput.')
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:
    if traced is not None:
     for p in traced.programs:
      if p.trace is not None:tt.release_trace(device,p.trace)
    tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})
if __name__=='__main__':main()
