"""Full reusable DD search and sticky-stop audit on live native directions."""
import os,fcntl,sys,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';root=DATA/'decplm/mujoco-adaptive';folder=root/'dd-parallel-search-v1';folder.mkdir(exist_ok=True);path=folder/'native.json'
 if path.exists():raise FileExistsError(path)
 proof_path=root/'dd-live-search-v1/native.json';proof=read_json(proof_path);assert proof['passed'] and closed(proof['sources_sha256']);hashes={**proof['sources_sha256'],str(proof_path):digest(proof_path)}
 for name in ('mujoco_dd_parallel_search_runtime_v1.py','mujoco_dd_parallel_search_runtime_v1_native.py','mujoco_dd_parallel_finish_runtime_v1.py','kernels/mujoco_dd_parallel_finish_contact_v1.cpp','kernels/mujoco_dd_parallel_finish_rows_v1.cpp','kernels/mujoco_dd_parallel_finish_reduce_v1.cpp'):
  p=ROOT/'tt_isaac'/name;hashes[str(p)]=digest(p)
 source=root/'newton-fp64-search-v1';reference=read_json(source/'reference.json');fixtures=[]
 for row in reference['records']:
  with np.load(source/row['file']) as z:fixtures.append({k:z[k].copy() for k in z.files})
 report=dict(passed=False,state='running',sources_sha256=hashes,records=[],trace_allocation_tracking=True,physics_cpu_fallback=False,scope='Reusable full DD search on live FP64 assembly/direction; includes altered-input sticky-stop test, not whole-world trajectory.');device=None;trace=None
 with device_lock_path().open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   import torch,ttnn as tt
   from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
   from .generated_runtime import device_only
   from .mujoco_newton_fp64_active_runtime import DeviceNewtonFP64Linear
   from .mujoco_newton_raw_direction_runtime import DeviceRawNewtonDirection
   from .mujoco_dd_parallel_search_runtime_v1 import DeviceDDSearch
   assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=128*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   def upload(x):return tt.from_torch(torch.from_numpy(x.copy()),dtype=tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=device)
   batches=[[upload(v[f'input_{i}']) for i in range(7)]+[upload(v['free'])] for v in fixtures];changed=[upload(v['input_0']+np.float32(1.)) for v in fixtures];slots=[tt.clone(x) for x in batches[0]]
   for batch,change in zip(batches,changed):
    for a,b in zip(batch,slots):tt.copy(a,b)
    tt.copy(change,slots[0])
   linear=DeviceNewtonFP64Linear(device,16,reference['metadata'][0]);direction=DeviceRawNewtonDirection(device,16);search=DeviceDDSearch(device,16,reference['metadata'])
   def run():linear(*slots[:7]);direction(*linear.outputs[:2]);search(slots[:7],slots[7],direction.raw)
   with device_only(utils):
    search.reset();run();tt.synchronize_device(device);search.reset();trace=tt.begin_trace_capture(device,cq_id=0);run();tt.end_trace_capture(device,trace,cq_id=0)
   sticky_total=0
   for row,v,batch,change in zip(reference['records'],fixtures,batches,changed):
    for a,b in zip(batch,slots):tt.copy(a,b)
    with device_only(utils):
     search.reset();tt.synchronize_device(device);start=time.perf_counter();tt.execute_trace(device,trace,cq_id=0,blocking=True);elapsed=time.perf_counter()-start
    raw=tt.to_torch(search.raw).numpy().copy().view('float64');flags=tt.to_torch(search.flags).numpy().copy();outputs=[tt.to_torch(x).numpy().copy() for x in (search.acc,search.force,search.reaction)]
    old=root/'dd-live-search-v1'/f"case-{row['step']}-{row['state']}.npz"
    with np.load(old) as z:np.testing.assert_allclose(raw,z['search_raw'],rtol=1e-10,atol=1e-9);assert np.array_equal(flags,z['search_flags'])
    hashes[str(old)]=digest(old)
    for key,value in (('acceleration',raw[:,:54]),('force',raw[:,64:292]),('reaction',raw[:,320:374]),('cost',raw[:,384]),('norm',raw[:,385])):np.testing.assert_allclose(value,v[key],rtol=1e-9,atol=1e-8)
    assert np.array_equal(raw[:,389].astype(bool),v['done']);assert not np.count_nonzero(flags[:,1]);done=flags[:,0]!=0;sticky_total+=int(done.sum())
    for i,x in enumerate(slots):assert tt.to_torch(x).numpy().tobytes()==(v[f'input_{i}'] if i<7 else v['free']).tobytes()
    tt.copy(change,slots[0])
    with device_only(utils):tt.execute_trace(device,trace,cq_id=0,blocking=True)
    sticky=tt.to_torch(search.raw).numpy().copy().view('float64');sticky_flags=tt.to_torch(search.flags).numpy().copy();assert sticky[done].tobytes()==raw[done].tobytes() and sticky_flags[done].tobytes()==flags[done].tobytes()
    for tensor,before in zip((search.acc,search.force,search.reaction),outputs):assert tt.to_torch(tensor).numpy()[done].tobytes()==before[done].tobytes()
    p=folder/f"case-{row['step']}-{row['state']}.npz";np.savez_compressed(p,raw=raw,flags=flags,sticky=sticky,sticky_flags=sticky_flags);hashes[str(p)]=digest(p);report['records'].append(dict(**row,sticky_environments=int(done.sum()),diagnostic_seconds=elapsed));write_json(path,report)
   assert sticky_total>0
   report.update(passed=True,state='checked',environments=160,replays=20,sticky_environments=sticky_total,done_exact=True,inputs_unchanged=True)
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:
    if trace is not None:tt.release_trace(device,trace)
    tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})
 print('DD_SEARCH_RUNTIME_PASS',report['records'],flush=True)
if __name__=='__main__':main()
