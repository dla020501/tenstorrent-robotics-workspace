"""All provider active masks, stale output retention, reactivation and assembly."""
import fcntl,os,sys,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';root=DATA/'decplm/mujoco-adaptive';folder=root/'collision-pair-mask-v2';folder.mkdir(exist_ok=True);path=folder/'native.json'
 if path.exists():raise FileExistsError(path)
 p=root/'batch16-dd-broadcast-v1/audit.json';proof=read_json(p);assert proof['passed'] and closed(proof['sources_sha256']);hashes={**proof['sources_sha256'],str(p):digest(p)}
 for p in [Path(__file__),ROOT/'tt_isaac/mujoco_collision_pair_mask_runtime_v1.py',*sorted((ROOT/'tt_isaac/kernels').glob('*_reader_pair_masked_v1.cpp'))]:hashes[str(p)]=digest(p)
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
   from .mujoco_collision_pair_mask_runtime_v1 import install
   torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=1024*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   def upload(x):return tt.from_torch(torch.from_numpy(x.copy()),dtype=tt.uint32 if x.dtype==np.uint32 else tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=device)
   runtime=BatchCollision(device,utils,16);raw_install(runtime);original=dict(runtime.providers);install(runtime);masked=dict(runtime.providers);assert len(masked)==57
   batches=[[upload(v) for v in f] for f in fixtures]
   def assembled_equal(x,y):
    # Preserve original negative-contact indices and all their geometry.
    mask=x[0]<0
    assert np.array_equal(mask,y[0]<0),'negative contact indices changed'
    for i in range(3):assert x[i][mask].tobytes()==y[i][mask].tobytes(),('selected geometry',i)
    for i in range(3,len(x)):assert x[i].tobytes()==y[i].tobytes(),('control/status',i)
   for index,args in enumerate(batches):
    with device_only(utils):runtime.broadphase(*args)
    natural=tt.to_torch(runtime.broadphase.raw_pairs).numpy().copy()
    for pattern in ('off','alternating','natural'):
     flags=natural.copy()
     if pattern=='off':flags.fill(0)
     elif pattern=='alternating':flags.reshape(16,-1)[:,::2]=0
     flag_tensor=upload(flags)
     with device_only(utils):tt.copy(flag_tensor,runtime.broadphase.raw_pairs)
     for name,p in original.items():
      with device_only(utils):p(*args)
      expected=[tt.to_torch(v).numpy().copy() for v in p.outputs]
      with device_only(utils):masked[name](*args)
      actual=[tt.to_torch(v).numpy().copy() for v in p.outputs]
      start=masked[name].pair_start
      active=flags.reshape(16,-1)[:,start:start+p.pairs].reshape(-1).astype(bool)
      if pattern=='natural':assert not np.any(expected[0][~active,:p.slots]<0),(index,name,'broadphase false negative')
      for i in range(3):assert actual[i][active].tobytes()==expected[i][active].tobytes(),(index,pattern,name,i)
      columns=[i for i in range(actual[3].shape[1]) if runtime.modes[name]!=2 or i not in (7,8)]
      assert actual[3][active][:,columns].tobytes()==expected[3][active][:,columns].tobytes(),(index,pattern,name,'diagnostics')
      canonical=[np.ones_like(actual[0][~active]),np.zeros_like(actual[1][~active]),np.zeros_like(actual[2][~active]),np.zeros_like(actual[3][~active])]
      for slot in range(p.slots):canonical[2][:,slot*9:slot*9+9]=np.eye(3,dtype=np.float32).reshape(9)
      for i in range(4):
       if actual[i][~active].tobytes()!=canonical[i].tobytes():
        np.savez_compressed(folder/'mismatch.npz',actual=actual[i],expected=expected[i],active=active,flags=flags,start=start)
        raise AssertionError((index,pattern,name,'canonical',i,actual[i][~active][np.any(actual[i][~active]!=canonical[i],axis=1)][:10].tolist()))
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
     assembled_equal(snapshots['baseline'],snapshots['candidate'])
    report['records'].append(dict(fixture=index,providers=57,active_geometry_and_diagnostics_bit_exact=True,inactive_canonical=True,selected_negative_contacts_bit_exact=True));print('MASK_PASS',index,flush=True)
   runtime.providers=masked
   for field in (0,1):
    invalid=[v.copy() for v in fixtures[-1]];invalid[field][-1].flat[-1]=np.nan if field==0 else np.inf;args=[upload(v) for v in invalid]
    try:
     with device_only(utils,allow_control_vector=2960):runtime(*args)
    except FloatingPointError as error:assert str(error)=='Invalid broadphase geometry'
    else:raise AssertionError('Nonfinite geometry accepted')
   with device_only(utils,allow_control_vector=2960):out,real_flags,active=runtime(*batches[-1])
   recovered=[*[tt.to_torch(v).numpy().copy() for v in out],np.asarray(real_flags),np.asarray(active),tt.to_torch(runtime.status).numpy().copy()]
   assembled_equal(snapshots['baseline'],recovered)
   report.update(passed=True,state='checked',environments=128,providers=57,nonfinite_rejected_and_recovered=True,phase_samples=samples,phase_mean_seconds={k:float(np.mean(v)) for k,v in samples.items()},scope='All57 providers: off/alternating/natural pair masks, active geometry parity excluding cache counters, canonical inactive output, natural broadphase no negative-contact false negatives, selected assembled negative contacts and controls exact, invalid geometry recovery. Component timing only.')
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})
if __name__=='__main__':main()
