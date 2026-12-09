"""Full FP64 device Newton convergence with device-only FP32 state carry."""
import fcntl,os,sys
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';root=DATA/'decplm/mujoco-adaptive';folder=root/'newton-fp64-iteration-v1';path=folder/'adapter-native.json'
 if path.exists():raise FileExistsError('Preserve iterative native')
 r=read_json(folder/'reference.json');s=root/'newton-fp64-search-v1/native-v3.json';h=read_json(s);assert r['passed'] and h['passed'] and closed(r['sources_sha256']) and closed(h['sources_sha256'])
 sources={**r['sources_sha256'],**h['sources_sha256'],str(folder/'reference.json'):digest(folder/'reference.json'),str(s):digest(s),str(Path(__file__)):digest(__file__)}
 for name in ('mujoco_newton_fp64_adapter.py','kernels/mujoco_newton_diagnostics_reader.cpp'):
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
   from .mujoco_newton_fp64_search_runtime_v3 import DeviceNewtonFP64Search
   assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=128*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   def upload(x,dtype=tt.float32):return tt.from_torch(torch.from_numpy(x.copy()),dtype=dtype,layout=tt.ROW_MAJOR_LAYOUT,device=device)
   batches=[[upload(v[f'input_{i}']) for i in range(7)]+[upload(v['free'])] for v in fixtures];slots=[tt.clone(x) for x in batches[0]]
   for x,y in zip(batches[0],slots):tt.copy(x,y)
   from .mujoco_newton_fp64_adapter import FP64Iteration
   adapter=FP64Iteration(device,utils)
   with device_only(utils):adapter.prepare([slots[i] for i in (0,1,2,7,3,4,5,6)])
   slots=adapter.slots;search=adapter.search;done_slot=adapter.output_slots[3];error_slot=adapter.error_slot
   def run():adapter.run()
   with device_only(utils):
    run();tt.synchronize_device(device);search.reset();trace=tt.begin_trace_capture(device,cq_id=0);run();tt.end_trace_capture(device,trace,cq_id=0)
   replays=0
   for row,v,batch in zip(r['records'],fixtures,batches):
    for x,y in zip(batch,slots):tt.copy(x,y)
    counts=np.zeros(16,np.int32);old_done=np.zeros(16,np.uint32)
    with device_only(utils,allow_control_vector=16):
     search.reset()
     for iteration in range(50):
      tt.execute_trace(device,trace,cq_id=0,blocking=True);replays+=1
      done=np.array(utils.get_control_flags(done_slot),np.uint32);errors=np.array(utils.get_control_flags(error_slot),np.uint32);assert not errors.any();assert np.all(done>=old_done)
      counts+=old_done==0;old_done=done
      if done.all():break
     else:raise RuntimeError('Original 50 iteration bound exceeded')
    raw=tt.to_torch(search.raw).numpy().copy().view('float64');acc=tt.to_torch(slots[0]).numpy().copy();flags=tt.to_torch(search.flags).numpy().copy();actual=dict(acceleration=raw[:,:54],force=raw[:,64:292],reaction=raw[:,320:374],cost=raw[:,384],norm=raw[:,385]);maximum={}
    p=folder/f"adapter-native-{row['step']}.npz";np.savez_compressed(p,raw=raw,acceleration_carried=acc,flags=flags,iterations=counts);sources[str(p)]=digest(p)
    for output,key in zip(adapter.output_slots,('acceleration','force','reaction','done','cost','norm')):
     expected=flags[:,0] if key=='done' else actual[key].astype('float32');np.testing.assert_array_equal(tt.to_torch(output).numpy(),expected)
    np.testing.assert_array_equal(counts,v['iterations']);np.testing.assert_array_equal(acc,raw[:,:54].astype('float32'))
    for name,value in actual.items():np.testing.assert_allclose(value,v[name],rtol=1e-8,atol=1e-7);maximum[name]=float(abs(value-v[name]).max())
    for i,x in enumerate(slots[1:],1):assert tt.to_torch(x).numpy().tobytes()==(v[f'input_{i}'] if i<7 else v['free']).tobytes()
    report['records'].append(dict(**row,max_errors=maximum,iterations_native=counts.tolist(),inputs_except_acceleration_unchanged=True));print('FP64_ITERATIVE_NATIVE_PASS',row['step'],counts.tolist(),maximum,flush=True)
   report.update(passed=True,state='checked',environments=80,replays=replays,original_iteration_bound=50,scope='Full compact Newton convergence at recorded inputs; not complete trajectory accuracy')
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:
    if trace is not None:tt.release_trace(device,trace)
    tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})

if __name__=='__main__':main()
