"""One complete device FP64 Newton iteration and sticky convergence checks."""
import fcntl,os,sys,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';folder=DATA/'decplm/mujoco-adaptive/newton-fp64-search-v1';path=folder/'native-affine-v1.json'
 if path.exists():raise FileExistsError('Preserve search native')
 r=read_json(folder/'reference.json');h=read_json(folder/'host-affine-v3.json');assert r['passed'] and h['passed'] and closed(h['sources_sha256'])
 sources={**h['sources_sha256'],str(folder/'host-affine-v3.json'):digest(folder/'host-affine-v3.json')}
 for name in ('mujoco_newton_fp64_search_affine_native.py','mujoco_newton_fp64_search_affine_runtime.py','kernels/mujoco_newton_fp64_search_affine_reader.cpp'):
  p=ROOT/'tt_isaac'/name;sources[str(p)]=digest(p)
 fixtures=[]
 for row in r['records']:
  with np.load(folder/row['file']) as z:fixtures.append({k:z[k].copy() for k in z.files})
 report=dict(passed=False,state='running',sources_sha256=sources,records=[],trace_allocation_tracking=True,physics_cpu_fallback=False,trajectory_accuracy_verified=False,cpu_speedup_verified=False);device=None;trace=None
 with device_lock_path().open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   import torch,ttnn as tt
   from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
   from .generated_runtime import device_only
   from .mujoco_newton_fp64_runtime_v2 import DeviceNewtonFP64Linear
   from .mujoco_newton_raw_direction_runtime import DeviceRawNewtonDirection
   from .mujoco_newton_fp64_search_affine_runtime import DeviceNewtonFP64Search
   assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=128*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   def upload(x):return tt.from_torch(torch.from_numpy(x.copy()),dtype=tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=device)
   batches=[[upload(v[f'input_{i}']) for i in range(7)]+[upload(v['free'])] for v in fixtures];slots=[tt.clone(x) for x in batches[0]]
   for x,y in zip(batches[0],slots):tt.copy(x,y)
   linear=DeviceNewtonFP64Linear(device,16,r['metadata'][0]);direction=DeviceRawNewtonDirection(device,16);search=DeviceNewtonFP64Search(device,16,r['metadata']);search.reset()
   def run():linear(*slots[:7]);direction(*linear.outputs[:2]);search(slots[:7],slots[7],direction.raw)
   with device_only(utils):
    run();tt.synchronize_device(device);search.reset();trace=tt.begin_trace_capture(device,cq_id=0);run();tt.end_trace_capture(device,trace,cq_id=0)
   def read():return tt.to_torch(search.raw).numpy().copy().view('float64'),tt.to_torch(search.flags).numpy().copy()
   def compare(raw,flags,v,mask):
    assert np.all(flags[:,1:]==0)
    actual=dict(acceleration=raw[:,:54],force=raw[:,64:292],reaction=raw[:,320:374],cost=raw[:,384],norm=raw[:,385]);errors={}
    for name,value in actual.items():
     np.testing.assert_allclose(value[mask],v[name][mask],rtol=1e-9,atol=1e-8);errors[name]=float(abs(value[mask]-v[name][mask]).max()) if mask.any() else 0.
    np.testing.assert_array_equal(flags[mask,0],v['done'][mask]);return errors
   sticky_count=0
   for index,(row,v,batch) in enumerate(zip(r['records'],fixtures,batches)):
    for x,y in zip(batch,slots):tt.copy(x,y)
    with device_only(utils):
     search.reset();start=time.perf_counter();tt.execute_trace(device,trace,cq_id=0,blocking=True);elapsed=time.perf_counter()-start
    raw,flags=read();errors=compare(raw,flags,v,np.ones(16,bool))
    for output,value in ((search.acc,raw[:,:54]),(search.force,raw[:,64:292]),(search.reaction,raw[:,320:374])):np.testing.assert_array_equal(tt.to_torch(output).numpy()[:,:value.shape[1]],value.astype('float32'))
    for i,x in enumerate(slots):assert tt.to_torch(x).numpy().tobytes()==(v[f'input_{i}'] if i<7 else v['free']).tobytes()
    next_index=(index+1)%len(fixtures)
    for x,y in zip(batches[next_index],slots):tt.copy(x,y)
    with device_only(utils):tt.execute_trace(device,trace,cq_id=0,blocking=True)
    sticky,sticky_flags=read();done=flags[:,0].astype(bool);assert sticky[done].tobytes()==raw[done].tobytes();np.testing.assert_array_equal(sticky_flags[done],flags[done]);compare(sticky,sticky_flags,fixtures[next_index],~done);sticky_count+=int(done.sum())
    p=folder/f"native-affine-v1-{row['step']}-{row['state']}.npz";np.savez_compressed(p,raw=raw,flags=flags,sticky=sticky,sticky_flags=sticky_flags);sources[str(p)]=digest(p)
    previous=folder/f"native-v3-{row['step']}-{row['state']}.npz";sources[str(previous)]=digest(previous)
    with np.load(previous) as z:
     for key,value in dict(flags=flags,sticky_flags=sticky_flags).items():assert value.tobytes()==z[key].tobytes()
     for key,value in dict(raw=raw,sticky=sticky).items():
      np.testing.assert_array_equal(value[:,:54].astype('float32'),z[key][:,:54].astype('float32'))
      np.testing.assert_allclose(value[:,:386],z[key][:,:386],rtol=1e-9,atol=1e-8)
    report['records'].append(dict(**row,max_errors=errors,diagnostic_replay_seconds=elapsed,inputs_unchanged=True,sticky_lanes=int(done.sum())));print('FP64_SEARCH_NATIVE_PASS',row['step'],row['state'],errors,int(done.sum()),elapsed,flush=True)
   assert sticky_count>0
   report.update(acceleration_handoff_bit_exact_previous_device=True,done_exact_previous_device=True,fp64_outputs_match_oracle=True,passed=True,state='checked',environments=160,replays=20,sticky_lanes=sticky_count,scope='One full FP64 iteration and sticky convergence; full trajectories unverified')
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:
    if trace is not None:tt.release_trace(device,trace)
    tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})

if __name__=='__main__':main()
