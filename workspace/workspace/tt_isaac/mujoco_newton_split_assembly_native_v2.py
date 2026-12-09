"""Tracked NPU FP64 Newton assembly against same-input CPU oracle."""
import fcntl,os,sys,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';folder=DATA/'decplm/mujoco-adaptive/newton-fp64-v1';path=folder/'native-split-assembly-v2.json'
 if path.exists():raise FileExistsError('Preserve native')
 r=read_json(folder/'reference.json');h=read_json(folder/'host-active-v1.json');assert r['passed'] and h['passed'] and closed(h['sources_sha256'])
 sources={**h['sources_sha256'],str(folder/'host-active-v1.json'):digest(folder/'host-active-v1.json')}
 for name in ('mujoco_newton_split_assembly_native_v2.py','mujoco_newton_split_assembly_runtime_v2.py','kernels/mujoco_newton_split_assembly_contact_v2.cpp','kernels/mujoco_newton_split_assembly_rows_v2.cpp','kernels/mujoco_newton_split_assembly_v2.hpp','kernels/mujoco_newton_split_assembly_merge_v2.cpp'):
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
   from .mujoco_newton_split_assembly_runtime_v2 import DeviceNewtonFP64Linear
   assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=128*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   def upload(x):return tt.from_torch(torch.from_numpy(x.copy()),dtype=tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=device)
   batches=[[upload(v[f'input_{i}']) for i in range(7)] for v in fixtures];slots=[tt.clone(x) for x in batches[0]]
   for x,y in zip(batches[0],slots):tt.copy(x,y)
   kernel=DeviceNewtonFP64Linear(device,16,r['impratio'])
   with device_only(utils):
    kernel(*slots);tt.synchronize_device(device);trace=tt.begin_trace_capture(device,cq_id=0);kernel(*slots);tt.end_trace_capture(device,trace,cq_id=0)
   for row,v,batch in zip(r['records'],fixtures,batches):
    for x,y in zip(batch,slots):tt.copy(x,y)
    with device_only(utils):
     start=time.perf_counter();tt.execute_trace(device,trace,cq_id=0,blocking=True);elapsed=time.perf_counter()-start
    raw=[tt.to_torch(x).numpy().copy().view('float64') for x in kernel.outputs]
    actual=dict(matrix=raw[0].reshape(16,54,64)[:,:,:54],gradient=raw[1][:,:54],force=raw[2][:,:228],reaction=raw[3][:,:54]);errors={}
    p=folder/f"native-split-assembly-v2-{row['step']}-{row['state']}.npz";np.savez_compressed(p,**actual);sources[str(p)]=digest(p)
    for name,value in actual.items():np.testing.assert_allclose(value,v[name],rtol=1e-10,atol=1e-9);errors[name]=float(abs(value-v[name]).max())
    old=folder/f"native-v2-{row['step']}-{row['state']}.npz";sources[str(old)]=digest(old)
    with np.load(old) as z:
     for key,value in actual.items():assert value.tobytes()==z[key].tobytes()
    for i,x in enumerate(slots):assert tt.to_torch(x).numpy().tobytes()==v[f'input_{i}'].tobytes()
    report['records'].append(dict(**row,max_errors=errors,diagnostic_replay_seconds=elapsed,inputs_unchanged=True));print('FP64_NATIVE_PASS',row['step'],row['state'],errors,elapsed,flush=True)
   report.update(bit_exact_previous_device=True,passed=True,state='checked',environments=160,replays=10,scope='Software FP64 device RISC assembly only; full Newton and trajectory not yet installed')
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:
    if trace is not None:tt.release_trace(device,trace)
    tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})

if __name__=='__main__':main()
