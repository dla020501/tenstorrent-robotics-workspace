"""Complete native DD factorization of recorded positive definite matrices."""
import os,fcntl,sys,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';root=DATA/'decplm/mujoco-adaptive';source=root/'dd-cholesky-host-v3';folder=root/'dd-factor-column-dma-adversarial-v1';folder.mkdir(exist_ok=True);path=folder/'native.json'
 if path.exists():raise FileExistsError(path)
 hashes={str(Path(__file__)):digest(__file__)};fixtures=[];p=source/'audit.json';proof=read_json(p);assert proof['passed'] and closed(proof['sources_sha256']);hashes.update(proof['sources_sha256']);hashes[str(p)]=digest(p)
 p=root/'dd-factor-native-v1/native.json';a=read_json(p);assert a['passed'] and closed(a['sources_sha256']);hashes.update(a['sources_sha256']);hashes[str(p)]=digest(p)
 ap=root/'dd-parallel-newton-phase-profile-v2/native.json';ar=read_json(ap);assert ar['passed'] and closed(ar['sources_sha256']);hashes.update(ar['sources_sha256']);hashes[str(ap)]=digest(ap)
 for name in ('mujoco_dd_guarded_direction_runtime_v2.py','kernels/mujoco_dd_guarded_direction_reader_v2.cpp','kernels/mujoco_dd_split_bits_v2.hpp','mujoco_dd_raw_output_runtime_v3.py','kernels/mujoco_dd_raw_output_reader_v3.cpp','mujoco_dd_raw_initialize_runtime_v1.py','kernels/mujoco_dd_raw_initialize_reader_v1.cpp','kernels/mujoco_dd_factor_group_reader_v28.cpp','kernels/mujoco_dd_factor_group_writer_v27.cpp','kernels/mujoco_dd_factor_group_compute_v28.cpp','mujoco_dd_factor_split_column_graph_v1.py','mujoco_dd_factor_split_column_codegen_v1.py','mujoco_dd_factor_split_rank_graph_v2.py','mujoco_dd_factor_split_rank_codegen_v2.py','kernels/mujoco_dd_factor_split_column_compute_v1.cpp','kernels/mujoco_dd_factor_split_column_gather_v1.cpp','kernels/mujoco_dd_factor_split_column_writer_v1.cpp','kernels/mujoco_dd_factor_split_rank_compute_v2.cpp','kernels/mujoco_dd_factor_split_rank_gather_v2.cpp','kernels/mujoco_dd_factor_split_rank_writer_v2.cpp','mujoco_dd_solve_broadcast_adversarial_v1.py','mujoco_dd_triangular_integer_runtime_v11.py','mujoco_dd_triangular_fused_graph_v1.py','mujoco_dd_triangular_fused_codegen_v1.py','kernels/mujoco_dd_triangular_integer_compute_v8.cpp','kernels/mujoco_dd_triangular_integer_reader_v10.cpp','kernels/mujoco_dd_triangular_integer_writer_v10.cpp','mujoco_dd_factor_group_runtime_v28.py','mujoco_dd_factor_graph_v1.py','mujoco_dd_factor_codegen_v1.py','kernels/mujoco_dd_factor_compute_v1.cpp','kernels/mujoco_dd_factor_gather_reader_v1.cpp','kernels/mujoco_dd_factor_writer_v1.cpp'):
  p=ROOT/'tt_isaac'/name;hashes[str(p)]=digest(p)
 for p in (ROOT/'tt_isaac/mujoco_dd_factor_column_dma_runtime_v1.py',ROOT/'tt_isaac/kernels/mujoco_dd_factor_column_dma_writer_v1.cpp'):hashes[str(p)]=digest(p)
 for row in proof['records']:
  p=source/f"case-{row['step']}-{row['state']}.npz"
  with np.load(p) as z:fixtures.append({k:z[k].copy() for k in z.files})
  hashes[str(p)]=digest(p)

 cases=[]
 def case(name,change):
  m=np.eye(54,dtype=np.float64);g=np.linspace(-1.,1.,54);change(m,g);cases.append((name,m,g))
 case('identity',lambda m,g:None)
 for label,value in [('zero',0.),('negative',-1.),('threshold_below',np.nextafter(1e-15,0.)),('threshold_equal',1e-15),('threshold_above',np.nextafter(1e-15,np.inf)),('tiny',1e-100),('large',1e100),('matrix_nan',np.nan),('matrix_inf',np.inf),('matrix_neginf',-np.inf)]:case(label,lambda m,g,v=value:m.__setitem__((17,17),v))
 for label,value in [('gradient_nan',np.nan),('gradient_inf',np.inf),('gradient_neginf',-np.inf)]:case(label,lambda m,g,v=value:g.__setitem__(11,v))
 case('upper_nan',lambda m,g:m.__setitem__((2,40),np.nan));case('lower_inf',lambda m,g:m.__setitem__((40,2),np.inf))
 case('all_zero',lambda m,g:m.fill(0.));case('all_negative',lambda m,g:m.__setitem__(np.diag_indices(54),-1.))
 case('duplicate_rows',lambda m,g:(m.__setitem__((0,1),1.),m.__setitem__((1,0),1.)))
 case('symmetry_overflow',lambda m,g:m.__setitem__((17,17),np.finfo(np.float64).max))
 case('asymmetric',lambda m,g:m.__setitem__((0,1),.1))
 while len(cases)%16:case('padding_identity_'+str(len(cases)),lambda m,g:None)
 fixtures=[]
 for offset in range(0,len(cases),16):fixtures.append(dict(matrix=np.stack([x[1] for x in cases[offset:offset+16]]),gradient=np.stack([x[2] for x in cases[offset:offset+16]]),labels=[x[0] for x in cases[offset:offset+16]]))
 fixtures.append(dict(matrix=np.tile(np.eye(54),(16,1,1)),gradient=np.ones((16,54)),labels=['recovery_'+str(i) for i in range(16)]))
 report=dict(passed=False,state='running',sources_sha256=hashes,records=[],trace_allocation_tracking=True,physics_cpu_fallback=False,scope='Native54-pivot factorization plus108 forward/backward steps on recorded raw FP64 SPD matrices and gradients, symmetrized/split on device. No intermediate CPU physics feedback. Rank/failure handling and direct live assembly integration remain unimplemented; Paired alternating-order timing includes DD input/output conversion and compares stable FP64 on identical raw inputs. Output rank metadata is unset; not trajectory or CPU speedup proof.');device=None;traces=[];samples={'dd':[],'fp64':[]}
 with device_lock_path().open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   import torch,ttnn as tt
   from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
   from .generated_runtime import device_only
   from .mujoco_dd_raw_output_runtime_v3 import Pack
   from .mujoco_newton_raw_direction_runtime import DeviceRawNewtonDirection
   from .mujoco_dd_guarded_direction_runtime_v2 import DeviceGuardedRawDirection
   from .mujoco_dd_raw_initialize_runtime_v1 import Initialize
   from .mujoco_dd_factor_column_dma_runtime_v1 import Factor
   from .mujoco_dd_triangular_integer_runtime_v11 import Solve
   assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=128*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   def upload(x):return tt.from_torch(torch.from_numpy(x.copy()),dtype=tt.uint32,layout=tt.ROW_MAJOR_LAYOUT,device=device)
   batches=[]
   for v in fixtures:
    matrix=np.pad(v['matrix'],((0,0),(0,0),(0,10))).reshape(864,64);gradient=np.pad(v['gradient'],((0,0),(0,10)));batches.append([upload(matrix.view(np.uint32)),upload(gradient.view(np.uint32))])
   slots=[tt.clone(t) for t in batches[0]]
   for batch in batches:
    for src,dst in zip(batch,slots):tt.copy(src,dst)
   kernel=Factor(device,slots);solver=Solve(device,kernel.outputs,[slots[1],slots[1]])
   pack=Pack(device,[*solver.outputs,kernel.status]);baseline=DeviceRawNewtonDirection(device,16);guard=DeviceGuardedRawDirection(device,16,pack.raw)
   def run():kernel();solver();pack();guard(*slots,kernel.status)
   functions=[run,lambda:baseline(*slots)]
   with device_only(utils):
    for fn in functions:fn()
    tt.synchronize_device(device)
    for fn in functions:
     trace=tt.begin_trace_capture(device,cq_id=0);fn();tt.end_trace_capture(device,trace,cq_id=0);traces.append(trace)
   all_passed=True
   for group,(v,batch) in enumerate(zip(fixtures,batches)):
    for src,dst in zip(batch,slots):tt.copy(src,dst)
    with device_only(utils):
     for trace in traces:tt.execute_trace(device,trace,cq_id=0,blocking=True)
    actual=tt.to_torch(pack.raw).numpy().copy().view(np.float64);expected=tt.to_torch(baseline.raw).numpy().copy().view(np.float64);status=tt.to_torch(kernel.status).numpy().copy()
    dest=folder/f'case-{group}.npz';np.savez_compressed(dest,matrix=v['matrix'],gradient=v['gradient'],actual=actual,expected=expected,status=status);hashes[str(dest)]=digest(dest)
    if group==len(fixtures)-1:assert np.all(status[:,3]==0)
    for label,x,y,s in zip(v['labels'],actual,expected,status):
     equal_rank=x[54]==y[54];equal_nan=np.array_equal(np.isnan(x[:54]),np.isnan(y[:54]));numeric=np.allclose(x[:54],y[:54],rtol=1e-8,atol=1e-7,equal_nan=True);ok=bool(equal_rank and equal_nan and numeric);all_passed&=ok
     row=dict(label=label,passed=ok,rank=float(x[54]),reference_rank=float(y[54]),finite_input=bool(s[1]),fp64_replay=bool(s[3]),matching_nan_pattern=equal_nan,numeric=bool(numeric));report['records'].append(row);print('STATUS_CASE',row,flush=True)
   report.update(passed=all_passed,state='checked',environments=len(fixtures)*16,scope='Adversarial recorded matrices and gradients against original device FP64 direction. Includes clamp boundaries, singularity, nonfinite values, extreme scale, and recovery. Not trajectory or CPU speedup proof.')
   if not all_passed:raise AssertionError('Status or direction mismatch; inspect all case records')
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:
    for trace in traces:tt.release_trace(device,trace)
    tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})
if __name__=='__main__':main()
