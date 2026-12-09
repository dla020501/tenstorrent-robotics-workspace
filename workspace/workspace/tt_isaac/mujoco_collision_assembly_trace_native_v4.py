"""Assembly parity, changing poses, inactive stale NaNs, errors and recovery."""
import fcntl,os,sys,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';root=DATA/'decplm/mujoco-adaptive';folder=root/'collision-assembly-trace-v4';folder.mkdir(exist_ok=True);path=folder/'native.json'
 if path.exists():raise FileExistsError(path)
 p=root/'batch16-raw-collision-v1/audit.json';proof=read_json(p);assert proof['passed'] and closed(proof['sources_sha256']);hashes={**proof['sources_sha256'],str(p):digest(p)}
 for name in ('mujoco_batch_collision_parallel_v4.py','mujoco_batch_collision_parallel_v5.py','kernels/mujoco_batch_collision_parallel_reset_reader_v3.cpp','kernels/mujoco_batch_collision_parallel_pack_reader_v2.cpp','kernels/mujoco_batch_collision_group_reader_v2.cpp','mujoco_collision_assembly_trace_native_v4.py','mujoco_collision_assembly_trace_runtime_v1.py'):
  p=ROOT/'tt_isaac'/name;hashes[str(p)]=digest(p)
 ref=read_json(DATA/'decplm/mujoco-broadphase/fused-v1/reference.json');fixtures=[]
 for start in (0,128,256):
  values=[]
  for c in ref['cases'][start:start+16]:
   assert digest(c['file'])==c['sha256'];hashes[c['file']]=c['sha256']
   with np.load(c['file']) as z:values.append((z['geom_xpos'].copy(),z['geom_xmat'].copy()))
  fixtures.append([np.stack(v) for v in zip(*values)])
 report=dict(passed=False,state='running',sources_sha256=hashes,records=[],physics_cpu_fallback=False,trace_allocation_tracking=True);device=assembly=None;samples={'baseline':[],'candidate':[]}
 with device_lock_path().open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   import torch,ttnn as tt
   from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
   from .generated_runtime import device_only
   from .mujoco_batch_collision_runtime_v5 import BatchCollision as OldCollision
   from .mujoco_batch_collision_parallel_v5 import BatchCollision
   from .mujoco_collision_raw_runtime_v1 import install
   from .mujoco_collision_assembly_trace_runtime_v1 import Assembly
   assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=1024*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   def upload(x):return tt.from_torch(torch.from_numpy(x.copy()),dtype=tt.uint32 if x.dtype==np.uint32 else tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=device)
   runtime=BatchCollision(device,utils,16);install(runtime);assembly=Assembly(runtime);batches=[[upload(v) for v in f] for f in fixtures]
   candidate_launch=runtime.launch
   def baseline(active):
    runtime.launch=lambda *args:OldCollision.launch(runtime,*args)
    try:return assembly.original(active)
    finally:runtime.launch=candidate_launch
   flags=np.zeros(tuple(runtime.broadphase.raw_groups.shape),np.uint32);zero_flags=upload(flags);flags[0,0]=1;active_flags=upload(flags)
   provider=runtime.providers['g0'];poison=np.zeros(tuple(provider.outputs[0].shape),np.float32);poison[0,0]=np.nan;poison_tensor=upload(poison)
   rng=np.random.default_rng(20261021);synthetic={}
   for name,p in runtime.providers.items():
    synthetic[name]=[upload(np.zeros(tuple(v.shape),np.uint32) if i==3 else rng.uniform(-1,1,tuple(v.shape)).astype(np.float32)) for i,v in enumerate(p.outputs)]
   all_flags=np.zeros(tuple(runtime.broadphase.raw_groups.shape),np.uint32);all_flags[:,assembly.indices]=1;all_flags_tensor=upload(all_flags)
   def snapshot():return [*[tt.to_torch(v).numpy().copy() for v in runtime.outputs],tt.to_torch(runtime.status).numpy().copy()]
   with device_only(utils,allow_control_vector=2960):
    for name,p in runtime.providers.items():
     for src,dst in zip(synthetic[name],p.outputs):tt.copy(src,dst)
    tt.copy(poison_tensor,provider.outputs[0]);tt.copy(zero_flags,runtime.broadphase.raw_groups)
    for args in batches:
     _,_,active=runtime(*args);baseline(active)
    assembly.capture()
   for index,args in enumerate(batches):
    with device_only(utils,allow_control_vector=2960):out,flags,active=runtime(*args)
    outputs=[]
    for repeat in range(4):
     for name,fn in ([('baseline',baseline),('candidate',assembly)] if repeat%2==0 else [('candidate',assembly),('baseline',baseline)]):
      with device_only(utils,allow_control_vector=2960):
       tt.synchronize_device(device);begin=time.perf_counter();fn(active);tt.synchronize_device(device);samples[name].append(time.perf_counter()-begin)
      outputs.append(snapshot())
    assert all(all(x.tobytes()==y.tobytes() for x,y in zip(outputs[0],s)) for s in outputs)
    report['records'].append(dict(fixture=index,bit_exact=True,active_groups=active));print('ASSEMBLY_TRACE_PASS',index,flush=True)
   with device_only(utils):
    for name,p in runtime.providers.items():
     for src,dst in zip(synthetic[name],p.outputs):tt.copy(src,dst)
    tt.copy(all_flags_tensor,runtime.broadphase.raw_groups)
   synthetic_outputs=[]
   for fn in (baseline,assembly):
    with device_only(utils,allow_control_vector=2960):fn(assembly.indices)
    synthetic_outputs.append(snapshot())
   assert all(x.tobytes()==y.tobytes() for x,y in zip(*synthetic_outputs))
   with device_only(utils):tt.copy(poison_tensor,provider.outputs[0]);tt.copy(zero_flags,runtime.broadphase.raw_groups)
   snapshots=[]
   for fn in (baseline,assembly):
    with device_only(utils,allow_control_vector=2960):fn([])
    snapshots.append(snapshot())
   assert all(x.tobytes()==y.tobytes() for x,y in zip(*snapshots))
   with device_only(utils):tt.copy(active_flags,runtime.broadphase.raw_groups)
   for fn in (baseline,assembly):
    try:
     with device_only(utils,allow_control_vector=2960):fn([0])
    except FloatingPointError as error:assert str(error)=='Invalid active narrowphase contact output/diagnostic'
    else:raise AssertionError('Active poisoned provider accepted')
   with device_only(utils,allow_control_vector=2960):runtime(*batches[-1])
   recovered=snapshot();assert all(x.tobytes()==y.tobytes() for x,y in zip(outputs[0],recovered))
   report.update(passed=True,state='checked',environments=64,providers=57,all57_synthetic_outputs_bit_exact=True,inactive_poison_ignored=True,active_poison_rejected=True,recovered=True,phase_samples=samples,phase_mean_seconds={k:float(np.mean(v)) for k,v in samples.items()},scope='Alternating-order assembly-only diagnostic, not matched whole-world throughput; original outputs/status bit-exact across poses and stale inactive data.')
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:
    if assembly is not None:
     for p in assembly.programs:
      if p.trace is not None:tt.release_trace(device,p.trace)
    tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})
if __name__=='__main__':main()
