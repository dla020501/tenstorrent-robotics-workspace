"""Separate traced assembly, direction and search latency on fixed real inputs."""
import os,sys,fcntl,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';root=DATA/'decplm/mujoco-adaptive';source=root/'newton-fp64-search-v1';folder=root/'cached-shared-preparation-trace-v2';folder.mkdir(exist_ok=True);path=folder/'native.json'
 if path.exists():raise FileExistsError(path)
 hashes={str(Path(__file__)):digest(__file__),str(ROOT/'tt_isaac/mujoco_dd_cached_shared_search_runtime_v2.py'):digest(ROOT/'tt_isaac/mujoco_dd_cached_shared_search_runtime_v2.py')}
 p=ROOT/'tt_isaac/mujoco_dd_cached_finish_runtime_v1.py';hashes[str(p)]=digest(p)
 for p in (root/'batch16-cached-shared-v1/audit.json',root/'batch16-cached-shared-fallback-v1/audit.json',root/'batch16-velocity-gather-v1/audit.json',root/'shared-dot-search-v1/native.json',root/'batch16-multikernel-v2/audit.json',root/'dd-parallel-search-v2/native.json',source/'native-parallel-v4.json',root/'newton-fp64-v1/native-active-v1.json'):
  a=read_json(p);assert a['passed'] and closed(a['sources_sha256']);hashes.update(a['sources_sha256']);hashes[str(p)]=digest(p)
 
 for version in (1,2):
  p=root/'newton-fp64-v1'/f'native-split-assembly-v{version}.json';a=read_json(p);assert a['passed'] and closed(a['sources_sha256']);hashes.update(a['sources_sha256']);hashes[str(p)]=digest(p)
 r=read_json(source/'reference.json');assert r['passed'] and closed(r['sources_sha256']);hashes.update(r['sources_sha256']);hashes[str(source/'reference.json')]=digest(source/'reference.json');fixtures=[]
 for row in r['records']:
  hashes[str(source/row['file'])]=digest(source/row['file'])
  with np.load(source/row['file']) as z:fixtures.append({k:z[k].copy() for k in z.files})
 report=dict(passed=False,state='running',sources_sha256=hashes,records=[],trace_allocation_tracking=True,physics_cpu_fallback=False,scope='Separate stage traces on recorded batch16 inputs, diagnostic synchronization/dispatch included; not complete simulation throughput or independent physics validation. Trace outputs compared exactly to unchanged current eager equations; whole-world original-C proof inherited.');device=None;traces=[]
 with device_lock_path().open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   import torch,ttnn as tt
   from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
   from .generated_runtime import device_only
   from .mujoco_newton_split_assembly_runtime_v2 import DeviceNewtonFP64Linear
   from .mujoco_dd_broadcast_direction_runtime_v1 import DeviceDDDirection
   from .mujoco_dd_shared_dot_search_runtime_v1 import DeviceDDSearch as DeviceNewtonFP64Search
   assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=128*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   def upload(x):return tt.from_torch(torch.from_numpy(x.copy()),dtype=tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=device)
   batches=[[upload(v[f'input_{i}']) for i in range(7)]+[upload(v['free'])] for v in fixtures];slots=[tt.clone(v) for v in batches[0]]
   for a,b in zip(batches[0],slots):tt.copy(a,b)
   linear=DeviceNewtonFP64Linear(device,16,r['metadata'][0]);direction=DeviceDDDirection(device,*linear.outputs[:2]);search=DeviceNewtonFP64Search(device,16,r['metadata'])
   from .mujoco_dd_gather_change_half_runtime_v2 import Probe as HalfGather
   search.gather=HalfGather(device,search.gather_inputs,r['metadata'][0])
   from .mujoco_dd_cached_shared_search_runtime_v2 import DeviceDDSearch as CachedSearch
   cached=CachedSearch(device,16,r['metadata'])
   with device_only(utils):
    cached.prepare_inputs(slots[:7],slots[7]);cached.prepare_inputs(slots[:7],slots[7])
   functions=[lambda:cached.prepare_inputs(slots[:7],slots[7]),lambda:linear(*slots[:7]),lambda:direction(*linear.outputs[:2]),lambda:search(slots[:7],slots[7],direction.raw),lambda:cached(slots[:7],slots[7],direction.raw)]
   with device_only(utils):
    search.reset();cached.reset()
    for fn in functions:fn()
    tt.synchronize_device(device);search.reset();cached.reset()
    for fn in functions:
     trace=tt.begin_trace_capture(device,cq_id=0);fn();tt.end_trace_capture(device,trace,cq_id=0);traces.append(trace)
   phases={name:[] for name in ('preparation_trace','assembly','direction','search','cached_search')}
   eager_preparation=[]
   for fixture_index,(row,v,batch) in enumerate(zip(r['records'],fixtures,batches)):
    for a,b in zip(batch,slots):tt.copy(a,b)
    with device_only(utils):
     cached.prepare_inputs(slots[:7],slots[7])
     search.reset();cached.reset()
     for fn in functions:fn()
    eager=tt.to_torch(search.raw).numpy().copy()
    for repeat in range(3):
     with device_only(utils):
      for src,dst in zip(batches[(fixture_index+1)%len(batches)],slots):tt.copy(src,dst)
      tt.synchronize_device(device);begin=time.perf_counter_ns();cached.prepare_inputs(slots[:7],slots[7]);tt.synchronize_device(device);eager_preparation.append((time.perf_counter_ns()-begin)*1e-9)
      for src,dst in zip(batch,slots):tt.copy(src,dst)
      search.reset();cached.reset();tt.synchronize_device(device)
      for name,trace in zip(phases,traces):
       begin=time.perf_counter_ns();tt.execute_trace(device,trace,cq_id=0,blocking=True);phases[name].append((time.perf_counter_ns()-begin)*1e-9)
     actual=tt.to_torch(search.raw).numpy().copy();np.testing.assert_array_equal(actual,eager);np.testing.assert_array_equal(tt.to_torch(cached.raw).numpy(),actual)
    report['records'].append(dict(**row,repeats=3,traced_output_bit_exact_to_current_eager=True,stale_different_fixture_preparation_overwritten=True))
   phases['preparation_eager']=eager_preparation
   report.update(passed=True,state='checked',environments=160,repeats=3,phases={name:dict(samples=values,mean_seconds=float(np.mean(values)),median_seconds=float(np.median(values))) for name,values in phases.items()})
   print('CACHED_SEARCH_PHASE_PASS',{k:v['mean_seconds'] for k,v in report['phases'].items()},flush=True)
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:
    for trace in traces:tt.release_trace(device,trace)
    tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})
if __name__=='__main__':main()
