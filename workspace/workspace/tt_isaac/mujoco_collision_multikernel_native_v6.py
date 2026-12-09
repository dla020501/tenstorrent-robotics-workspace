"""All provider active masks, stale output retention, reactivation and assembly."""
import fcntl,os,sys,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';root=DATA/'decplm/mujoco-adaptive';folder=root/'collision-multikernel-v6';folder.mkdir(exist_ok=True);path=folder/'native.json'
 if path.exists():raise FileExistsError(path)
 p=root/'batch16-dd-broadcast-v1/audit.json';proof=read_json(p);assert proof['passed'] and closed(proof['sources_sha256']);hashes={**proof['sources_sha256'],str(p):digest(p)}
 for p in [Path(__file__),ROOT/'tt_isaac/mujoco_collision_multikernel_runtime_v4.py',ROOT/'tt_isaac/mujoco_batch_collision_multikernel_v4.py',*sorted((ROOT/'tt_isaac/kernels').glob('*_reader_masked_v1.cpp'))]:hashes[str(p)]=digest(p)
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
   from .mujoco_collision_multikernel_runtime_v4 import Scheduler
   from .mujoco_batch_collision_multikernel_v4 import BatchCollision as MultiCollision
   torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=1024*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   def upload(x):return tt.from_torch(torch.from_numpy(x.copy()),dtype=tt.uint32 if x.dtype==np.uint32 else tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=device)
   runtime=BatchCollision(device,utils,16);raw_install(runtime);runtime.scheduler=Scheduler(runtime)
   baseline=lambda *args:runtime(*args)
   candidate=lambda *args:MultiCollision.__call__(runtime,*args)
   batches=[[upload(v) for v in f] for f in fixtures]
   all_active=[i for i,g in enumerate(runtime.groups) if g['id'] in runtime.providers]
   markers={name:[upload(np.full(tuple(v.shape),0x12345678 if i==3 else .125,dtype=np.uint32 if i==3 else np.float32)) for i,v in enumerate(p.outputs)] for name,p in runtime.providers.items()}
   for fixture,pattern in ((0,'off'),(7,'alternating'),(0,'on')):
    flags=np.zeros(tuple(runtime.broadphase.raw_groups.shape),dtype=np.uint32)
    for group in range(185):flags[:,group]=0 if pattern=='off' else (np.arange(16)+group)%2 if pattern=='alternating' else 1
    uploaded=upload(flags)
    with device_only(utils):tt.copy(uploaded,runtime.broadphase.raw_groups)
    args=batches[fixture];expected={}
    for name,p in runtime.providers.items():
     with device_only(utils):p(*args)
     expected[name]=[tt.to_torch(v).numpy().copy() for v in p.outputs]
    with device_only(utils):
     for name,p in runtime.providers.items():
      for src,dst in zip(markers[name],p.outputs):tt.copy(src,dst)
     runtime.scheduler.run(all_active,args)
    for name,p in runtime.providers.items():
     actual=[tt.to_torch(v).numpy().copy() for v in p.outputs];group=runtime.scheduler.providers[name].group_index
     active=np.repeat(flags[:,group].astype(bool),p.pairs)
     for i in range(3):assert actual[i][active].tobytes()==expected[name][i][active].tobytes(),(fixture,pattern,name,i)
     columns=[i for i in range(actual[3].shape[1]) if runtime.modes[name]!=2 or i not in (7,8)]
     assert actual[3][active][:,columns].tobytes()==expected[name][3][active][:,columns].tobytes(),(fixture,pattern,name,'diagnostics')
     for i in range(4):assert np.all(actual[i][~active]==(0x12345678 if i==3 else .125)),(fixture,pattern,name,'inactive sentinel',i)
   report['all_57_simultaneous_providers_and_mask_transitions_verified']=True
   for index,args in enumerate(batches):
    snapshots={}
    # Warm both complete paths, then alternate timing order.
    with device_only(utils,allow_control_vector=2960):
     for run in (baseline,candidate):run(*args)
    for repeat in range(4):
     order=[('baseline',baseline),('candidate',candidate)]
     if repeat%2:order.reverse()
     for label,run in order:
      with device_only(utils,allow_control_vector=2960):
       tt.synchronize_device(device);begin=time.perf_counter();out,real_flags,active=run(*args);tt.synchronize_device(device);samples[label].append(time.perf_counter()-begin)
      snapshots[label]=[*[tt.to_torch(v).numpy().copy() for v in out],np.asarray(real_flags),np.asarray(active),tt.to_torch(runtime.status).numpy().copy()]
     assert all(x.tobytes()==y.tobytes() for x,y in zip(snapshots['baseline'],snapshots['candidate']))
    report['records'].append(dict(fixture=index,providers=57,assembled_bit_exact=True));print('MASK_PASS',index,flush=True)

   for field in (0,1):
    invalid=[v.copy() for v in fixtures[-1]];invalid[field][-1].flat[-1]=np.nan if field==0 else np.inf;args=[upload(v) for v in invalid]
    try:
     with device_only(utils,allow_control_vector=2960):candidate(*args)
    except FloatingPointError as error:assert str(error)=='Invalid broadphase geometry'
    else:raise AssertionError('Nonfinite geometry accepted')
   with device_only(utils,allow_control_vector=2960):out,real_flags,active=candidate(*batches[-1])
   recovered=[*[tt.to_torch(v).numpy().copy() for v in out],np.asarray(real_flags),np.asarray(active),tt.to_torch(runtime.status).numpy().copy()]
   assert all(x.tobytes()==y.tobytes() for x,y in zip(recovered,snapshots['baseline']))
   report.update(passed=True,state='checked',environments=128,providers=57,nonfinite_rejected_and_recovered=True,phase_samples=samples,phase_mean_seconds={k:float(np.mean(v)) for k,v in samples.items()},scope='Eight audited trajectory pose batches, unchanged full assembled geometry/control/status under co-scheduled original kernels, invalid geometry/recovery. Paired component timing only; no whole-world claim.')
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})
if __name__=='__main__':main()
