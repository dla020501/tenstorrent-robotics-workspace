"""Complete native DD factorization of recorded positive definite matrices."""
import os,fcntl,sys,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';root=DATA/'decplm/mujoco-adaptive';source=root/'dd-cholesky-host-v3';folder=root/'dd-solve-live-assembly-native-v1';folder.mkdir(exist_ok=True);path=folder/'native.json'
 if path.exists():raise FileExistsError(path)
 hashes={};fixtures=[];p=source/'audit.json';proof=read_json(p);assert proof['passed'] and closed(proof['sources_sha256']);hashes.update(proof['sources_sha256']);hashes[str(p)]=digest(p)
 p=root/'dd-factor-native-v1/native.json';a=read_json(p);assert a['passed'] and closed(a['sources_sha256']);hashes.update(a['sources_sha256']);hashes[str(p)]=digest(p)
 for name in ('mujoco_dd_raw_initialize_runtime_v1.py','kernels/mujoco_dd_raw_initialize_reader_v1.cpp','kernels/mujoco_dd_factor_group_reader_v18.cpp','kernels/mujoco_dd_factor_group_writer_v18.cpp','kernels/mujoco_dd_factor_group_compute_v20.cpp','mujoco_dd_factor_split_column_graph_v1.py','mujoco_dd_factor_split_column_codegen_v1.py','mujoco_dd_factor_split_rank_graph_v2.py','mujoco_dd_factor_split_rank_codegen_v2.py','kernels/mujoco_dd_factor_split_column_compute_v1.cpp','kernels/mujoco_dd_factor_split_column_gather_v1.cpp','kernels/mujoco_dd_factor_split_column_writer_v1.cpp','kernels/mujoco_dd_factor_split_rank_compute_v2.cpp','kernels/mujoco_dd_factor_split_rank_gather_v2.cpp','kernels/mujoco_dd_factor_split_rank_writer_v2.cpp','mujoco_dd_solve_live_assembly_native_v1.py','mujoco_dd_triangular_integer_runtime_v8.py','mujoco_dd_triangular_fused_graph_v1.py','mujoco_dd_triangular_fused_codegen_v1.py','kernels/mujoco_dd_triangular_integer_compute_v8.cpp','kernels/mujoco_dd_triangular_integer_reader_v4.cpp','kernels/mujoco_dd_triangular_integer_writer_v6.cpp','mujoco_dd_factor_group_runtime_v20.py','mujoco_dd_factor_graph_v1.py','mujoco_dd_factor_codegen_v1.py','kernels/mujoco_dd_factor_compute_v1.cpp','kernels/mujoco_dd_factor_gather_reader_v1.cpp','kernels/mujoco_dd_factor_writer_v1.cpp'):
  p=ROOT/'tt_isaac'/name;hashes[str(p)]=digest(p)
 for row in proof['records']:
  p=source/f"case-{row['step']}-{row['state']}.npz"
  with np.load(p) as z:fixtures.append({k:z[k].copy() for k in z.files})
  hashes[str(p)]=digest(p)
 assembly_folder=root/'newton-fp64-v1';ap=assembly_folder/'native-split-assembly-v2.json';ar=read_json(ap);assert ar['passed'] and closed(ar['sources_sha256']);hashes.update(ar['sources_sha256']);hashes[str(ap)]=digest(ap)
 ref=read_json(assembly_folder/'reference.json');hashes[str(assembly_folder/'reference.json')]=digest(assembly_folder/'reference.json')
 for row,v in zip(proof['records'],fixtures):
  rr=next(x for x in ref['records'] if x['step']==row['step'] and x['state']==row['state']);p=assembly_folder/rr['file'];hashes[str(p)]=digest(p)
  with np.load(p) as z:
   for i in range(7):v[f'input_{i}']=z[f'input_{i}'].copy()
 report=dict(passed=False,state='running',sources_sha256=hashes,records=[],trace_allocation_tracking=True,physics_cpu_fallback=False,scope='Native54-pivot factorization plus108 forward/backward steps on live device FP64 assembly from recorded original7 Newton input tensors, symmetrized/split on device. No intermediate CPU physics feedback. Rank/failure handling and full-world integration remain unimplemented; not trajectory or speedup proof.');device=None;trace=None
 with device_lock_path().open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   import torch,ttnn as tt
   from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
   from .generated_runtime import device_only
   from .mujoco_newton_split_assembly_runtime_v2 import DeviceNewtonFP64Linear
   from .mujoco_dd_raw_initialize_runtime_v1 import Initialize
   from .mujoco_dd_factor_group_runtime_v20 import Factor
   from .mujoco_dd_triangular_integer_runtime_v8 import Solve
   assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=128*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   def upload(x):return tt.from_torch(torch.from_numpy(x.copy()),dtype=tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=device)
   batches=[]
   for v in fixtures:
    batches.append([upload(v[f'input_{i}']) for i in range(7)])
   slots=[tt.clone(t) for t in batches[0]]
   for batch in batches:
    for src,dst in zip(batch,slots):tt.copy(src,dst)
   assembly=DeviceNewtonFP64Linear(device,16,ref['impratio']);initialize=Initialize(device,assembly.outputs[:2]);kernel=Factor(device,initialize.outputs[:2]);solver=Solve(device,kernel.outputs,initialize.outputs[2:])
   def run():assembly(*slots);initialize();kernel();solver()
   with device_only(utils):
    run();tt.synchronize_device(device);trace=tt.begin_trace_capture(device,cq_id=0);run();tt.end_trace_capture(device,trace,cq_id=0)
   for row,v,batch in zip(proof['records'],fixtures,batches):
    for src,dst in zip(batch,slots):tt.copy(src,dst)
    with device_only(utils):
     begin=time.perf_counter();tt.execute_trace(device,trace,cq_id=0,blocking=True);elapsed=time.perf_counter()-begin
    assembled=[tt.to_torch(x).numpy().copy().view(np.float64) for x in assembly.outputs[:2]];assert np.array_equal(assembled[0].reshape(16,54,64)[:,:,:54],v['matrix']);assert np.array_equal(assembled[1][:,:54],v['gradient'])
    raw=[tt.to_torch(x).numpy().copy().astype(np.float64) for x in kernel.outputs];factor=(raw[0]+raw[1]).reshape(16,64,64)[:,:54,:54];lower=np.tril(factor);assert np.isfinite(lower).all() and np.all(np.diagonal(lower,axis1=1,axis2=2)>0.)
    result=[tt.to_torch(x).numpy().copy().astype(np.float64) for x in solver.outputs];native=(result[0]+result[1]).reshape(16,64)[:,:54]
    errors=[];residuals=[];directions=[];factor_errors=[]
    for m,g,l,host,out in zip(v['matrix'],v['gradient'],lower,v['factor'],native):
     a=(m+m.T)*.5;expected=np.linalg.solve(a,-g);np.testing.assert_allclose(out,expected,rtol=1e-8,atol=1e-7)
     residual=float(np.linalg.norm(l@l.T-a,np.inf)/np.linalg.norm(a,np.inf));assert residual<1e-10
     errors.append(float(abs(out-expected).max()));residuals.append(residual);factor_errors.append(float(abs(l-np.tril(host)).max()));directions.append(out)
    p=folder/f"case-{row['step']}-{row['state']}.npz";np.savez_compressed(p,factor=factor,native_direction=np.stack(directions));hashes[str(p)]=digest(p)
    report['records'].append(dict(step=row['step'],state=row['state'],maximum_direction_error=max(errors),maximum_factor_error=max(factor_errors),maximum_reconstruction_error=max(residuals),diagnostic_seconds=elapsed));print('DD_SOLVE_CASE',report['records'][-1],flush=True)
   report.update(passed=True,state='checked',environments=160,pivots=8640,substitution_steps=17280,replays=10)
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:
    if trace is not None:tt.release_trace(device,trace)
    tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})
if __name__=='__main__':main()
