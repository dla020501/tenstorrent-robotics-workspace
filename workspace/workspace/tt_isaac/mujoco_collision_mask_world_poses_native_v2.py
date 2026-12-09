"""All provider active masks, stale output retention, reactivation and assembly."""
import fcntl,os,sys,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';root=DATA/'decplm/mujoco-adaptive';folder=root/'collision-mask-world-poses-v2';folder.mkdir(exist_ok=True);path=folder/'native.json'
 if path.exists():raise FileExistsError(path)
 p=root/'batch16-dd-broadcast-v1/audit.json';proof=read_json(p);assert proof['passed'] and closed(proof['sources_sha256']);hashes={**proof['sources_sha256'],str(p):digest(p)}
 for p in [Path(__file__),ROOT/'tt_isaac/mujoco_collision_mask_runtime_v2.py',*sorted((ROOT/'tt_isaac/kernels').glob('*_reader_masked_v2.cpp'))]:hashes[str(p)]=digest(p)
 refpath=root/'collision-mask-world-poses-v1/reference.json';ref=read_json(refpath);assert ref['passed'] and closed(ref['sources_sha256']);hashes.update(ref['sources_sha256']);hashes[str(refpath)]=digest(refpath);fixtures=[]
 for row in ref['records']:
  p=refpath.parent/row['file'];assert digest(p)==row['sha256'];hashes[str(p)]=digest(p)
  with np.load(p) as z:fixtures.append([z['position'].copy(),z['rotation'].copy()])

 report=dict(passed=False,state='running',sources_sha256=hashes,records=[],physics_cpu_fallback=False,trace_allocation_tracking=True);device=None;samples={'baseline':[],'candidate':[]}
 with device_lock_path().open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   import torch,ttnn as tt
   from .generated_runtime import device_only
   from .mujoco_batch_collision_parallel_v5 import BatchCollision
   from .mujoco_collision_raw_runtime_v1 import install as raw_install
   from .mujoco_collision_mask_runtime_v2 import install
   torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=1024*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   def upload(x):return tt.from_torch(torch.from_numpy(x.copy()),dtype=tt.uint32 if x.dtype==np.uint32 else tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=device)
   runtime=BatchCollision(device,utils,16);raw_install(runtime);original=dict(runtime.providers);install(runtime);masked=dict(runtime.providers);assert len(masked)==57
   batches=[[upload(v) for v in f] for f in fixtures]
   markers={};marker_values={}
   for name,p in original.items():
    arrays=[np.full(tuple(v.shape),0x12345678 if i==3 else .125,dtype=np.uint32 if i==3 else np.float32) for i,v in enumerate(p.outputs)]
    marker_values[name]=arrays;markers[name]=[upload(v) for v in arrays]
   for index,args in enumerate(batches):
    # Transition all-off -> alternating environments -> all-on with changing poses.
    flags=np.zeros(tuple(runtime.broadphase.raw_groups.shape),np.uint32)
    for group in range(185):flags[:,group]=0 if index==0 else (np.arange(16)+group)%2 if index==1 else 1
    with device_only(utils):tt.copy(upload(flags),runtime.broadphase.raw_groups)
    for name,p in original.items():
     with device_only(utils):p(*args)
     expected=[tt.to_torch(v).numpy().copy() for v in p.outputs]
     with device_only(utils):
      for src,dst in zip(markers[name],p.outputs):tt.copy(src,dst)
      masked[name](*args)
     actual=[tt.to_torch(v).numpy().copy() for v in p.outputs];group=masked[name].group_index
     for env in range(16):
      sl=slice(env*p.pairs,(env+1)*p.pairs)
      if flags[env,group]:
       for i in range(3):assert actual[i][sl].tobytes()==expected[i][sl].tobytes(),(index,name,env,i)
       # Vertex-cache read/hit counters are instrumentation, not contact semantics.
       columns=[i for i in range(actual[3].shape[1]) if runtime.modes[name]!=2 or i not in (7,8)]
       assert actual[3][sl][:,columns].tobytes()==expected[3][sl][:,columns].tobytes(),(index,name,env,'diagnostics')
      else:
       for i in range(4):assert actual[i][sl].tobytes()==marker_values[name][i][sl].tobytes(),(index,name,env,'inactive write',i)
    snapshots={}
    # Warm both complete paths, then alternate timing order.
    with device_only(utils,allow_control_vector=2960):
     for providers in (original,masked):runtime.providers=providers;runtime(*args)
    for repeat in range(4):
     order=[('baseline',original),('candidate',masked)]
     if repeat%2:order.reverse()
     for label,providers in order:
      runtime.providers=providers
      with device_only(utils,allow_control_vector=2960):
       tt.synchronize_device(device);begin=time.perf_counter();out,real_flags,active=runtime(*args);tt.synchronize_device(device);samples[label].append(time.perf_counter()-begin)
      snapshots[label]=[*[tt.to_torch(v).numpy().copy() for v in out],np.asarray(real_flags),np.asarray(active),tt.to_torch(runtime.status).numpy().copy()]
     assert all(x.tobytes()==y.tobytes() for x,y in zip(snapshots['baseline'],snapshots['candidate']))
    report['records'].append(dict(fixture=index,providers=57,active_geometry_and_diagnostics_bit_exact=True,inactive_sentinels_preserved=True,assembled_bit_exact=True));print('MASK_PASS',index,flush=True)
   runtime.providers=masked
   for field in (0,1):
    invalid=[v.copy() for v in fixtures[-1]];invalid[field][-1].flat[-1]=np.nan if field==0 else np.inf;args=[upload(v) for v in invalid]
    try:
     with device_only(utils,allow_control_vector=2960):runtime(*args)
    except FloatingPointError as error:assert str(error)=='Invalid broadphase geometry'
    else:raise AssertionError('Nonfinite geometry accepted')
   with device_only(utils,allow_control_vector=2960):out,real_flags,active=runtime(*batches[-1])
   recovered=[*[tt.to_torch(v).numpy().copy() for v in out],np.asarray(real_flags),np.asarray(active),tt.to_torch(runtime.status).numpy().copy()]
   assert all(x.tobytes()==y.tobytes() for x,y in zip(recovered,snapshots['baseline']))
   report.update(passed=True,state='checked',environments=128,providers=57,nonfinite_rejected_and_recovered=True,phase_samples=samples,phase_mean_seconds={k:float(np.mean(v)) for k,v in samples.items()},scope='All57 providers: off/alternating/on masks with changing poses, active output parity excluding cache read/hit counters, exact inactive sentinels, complete natural-mask assembly parity and recovery. Paired diagnostic timing is not whole-world throughput.')
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})
if __name__=='__main__':main()
