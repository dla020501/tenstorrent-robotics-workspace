"""Native DD pivot block on all recorded real Cholesky pivot intermediates."""
import os,fcntl,sys,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';root=DATA/'decplm/mujoco-adaptive';source=root/'dd-cholesky-host-v2';folder=root/'dd-pivot-native-v1';folder.mkdir(exist_ok=True);path=folder/'native.json'
 if path.exists():raise FileExistsError(path)
 p=source/'audit.json';a=read_json(p);assert a['passed'] and closed(a['sources_sha256']);hashes={**a['sources_sha256'],str(p):digest(p)}
 for name in ('mujoco_dd_pivot_native_v1.py','mujoco_dd_pivot_graph_v1.py','mujoco_dd_pivot_codegen_v1.py','mujoco_dd_pivot_runtime_v1.py','mujoco_dd_change_graph.py','kernels/mujoco_dd_pivot_compute_v1.cpp','kernels/mujoco_dd_pivot_reader_v1.cpp','kernels/mujoco_dd_pivot_writer_v1.cpp'):
  p=ROOT/'tt_isaac'/name;hashes[str(p)]=digest(p)
 fixtures=[]
 for row in a['records']:
  p=source/f"case-{row['step']}-{row['state']}.npz"
  with np.load(p) as z:fixtures.append({k:z[k].copy() for k in z.files})
  hashes[str(p)]=digest(p)
 report=dict(passed=False,state='running',sources_sha256=hashes,records=[],trace_allocation_tracking=True,physics_cpu_fallback=False,scope='Isolated native pivot block using recorded DD host Cholesky intermediates, all54 pivots of160 actual matrices. Not complete native factorization, trajectory or speedup proof.');device=None;trace=None
 with device_lock_path().open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   import torch,ttnn as tt
   from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
   from .generated_runtime import device_only
   from .mujoco_dd_pivot_runtime_v1 import Probe
   assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=128*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   def upload(x):return tt.from_torch(torch.from_numpy(x.copy()),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device)
   batches=[]
   for v in fixtures:
    tensors=[]
    for name,pad in (('numerator',0.),('diagonal',1.)):
     value=np.pad(v[name],((0,0),(0,10),(0,10)),constant_values=pad).reshape(2048,32);hi=value.astype(np.float32);lo=(value-hi.astype(np.float64)).astype(np.float32);tensors.extend((upload(hi),upload(lo)))
    batches.append(tensors)
   slots=[tt.clone(t) for t in batches[0]]
   for batch in batches:
    for src,dst in zip(batch,slots):tt.copy(src,dst)
   kernel=Probe(device,slots)
   with device_only(utils):
    kernel(0);tt.synchronize_device(device);trace=tt.begin_trace_capture(device,cq_id=0);kernel(0);tt.end_trace_capture(device,trace,cq_id=0)
   low=np.tril_indices(54)
   for row,v,batch in zip(a['records'],fixtures,batches):
    for src,dst in zip(batch,slots):tt.copy(src,dst)
    with device_only(utils):
     begin=time.perf_counter();tt.execute_trace(device,trace,cq_id=0,blocking=True);elapsed=time.perf_counter()-begin
    raw=[tt.to_torch(x).numpy().copy().astype(np.float64) for x in kernel.outputs];roots=(raw[0]+raw[1]).reshape(16,64,64)[:,:54,:54];columns=(raw[2]+raw[3]).reshape(16,64,64)[:,:54,:54]
    expected_root=np.sqrt(v['diagonal']);np.testing.assert_allclose(roots,expected_root,rtol=1e-10,atol=1e-9);np.testing.assert_allclose(columns[:,low[0],low[1]],v['factor'][:,low[0],low[1]],rtol=1e-10,atol=1e-9)
    errors=dict(root=float(abs(roots-expected_root).max()),column=float(abs(columns[:,low[0],low[1]]-v['factor'][:,low[0],low[1]]).max()))
    p=folder/f"case-{row['step']}-{row['state']}.npz";np.savez_compressed(p,root=roots,column=columns);hashes[str(p)]=digest(p);report['records'].append(dict(step=row['step'],state=row['state'],errors=errors,diagnostic_seconds=elapsed));print('DD_PIVOT_NATIVE_CASE',row['step'],row['state'],errors,flush=True)
   report.update(passed=True,state='checked',environments=160,pivots=8640,lower_triangle_values=237600,replays=10)
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:
    if trace is not None:tt.release_trace(device,trace)
    tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})
if __name__=='__main__':main()
