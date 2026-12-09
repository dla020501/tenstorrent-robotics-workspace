"""Complete native DD factorization of recorded positive definite matrices."""
import os,fcntl,sys,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';root=DATA/'decplm/mujoco-adaptive';source=root/'dd-cholesky-host-v3';folder=root/'dd-factor-column-dma-native-v1';folder.mkdir(exist_ok=True);path=folder/'native.json'
 if path.exists():raise FileExistsError(path)
 hashes={str(Path(__file__)):digest(__file__)};fixtures=[];p=source/'audit.json';proof=read_json(p);assert proof['passed'] and closed(proof['sources_sha256']);hashes.update(proof['sources_sha256']);hashes[str(p)]=digest(p)
 p=root/'dd-factor-native-v1/native.json';a=read_json(p);assert a['passed'] and closed(a['sources_sha256']);hashes.update(a['sources_sha256']);hashes[str(p)]=digest(p)
 ap=root/'dd-parallel-newton-phase-profile-v2/native.json';ar=read_json(ap);assert ar['passed'] and closed(ar['sources_sha256']);hashes.update(ar['sources_sha256']);hashes[str(ap)]=digest(ap)
 for name in ('mujoco_dd_guarded_direction_runtime_v2.py','kernels/mujoco_dd_guarded_direction_reader_v2.cpp','kernels/mujoco_dd_split_bits_v2.hpp','mujoco_dd_raw_output_runtime_v3.py','kernels/mujoco_dd_raw_output_reader_v3.cpp','mujoco_dd_raw_initialize_runtime_v1.py','kernels/mujoco_dd_raw_initialize_reader_v1.cpp','kernels/mujoco_dd_factor_group_reader_v28.cpp','kernels/mujoco_dd_factor_group_writer_v27.cpp','kernels/mujoco_dd_factor_group_compute_v28.cpp','mujoco_dd_factor_split_column_graph_v1.py','mujoco_dd_factor_split_column_codegen_v1.py','mujoco_dd_factor_split_rank_graph_v2.py','mujoco_dd_factor_split_rank_codegen_v2.py','kernels/mujoco_dd_factor_split_column_compute_v1.cpp','kernels/mujoco_dd_factor_split_column_gather_v1.cpp','kernels/mujoco_dd_factor_split_column_writer_v1.cpp','kernels/mujoco_dd_factor_split_rank_compute_v2.cpp','kernels/mujoco_dd_factor_split_rank_gather_v2.cpp','kernels/mujoco_dd_factor_split_rank_writer_v2.cpp','mujoco_dd_solve_broadcast_native_v1.py','mujoco_dd_triangular_integer_runtime_v11.py','mujoco_dd_triangular_fused_graph_v1.py','mujoco_dd_triangular_fused_codegen_v1.py','kernels/mujoco_dd_triangular_integer_compute_v8.cpp','kernels/mujoco_dd_triangular_integer_reader_v9.cpp','kernels/mujoco_dd_triangular_integer_writer_v9.cpp','mujoco_dd_factor_group_runtime_v28.py','mujoco_dd_factor_graph_v1.py','mujoco_dd_factor_codegen_v1.py','kernels/mujoco_dd_factor_compute_v1.cpp','kernels/mujoco_dd_factor_gather_reader_v1.cpp','kernels/mujoco_dd_factor_writer_v1.cpp'):
  p=ROOT/'tt_isaac'/name;hashes[str(p)]=digest(p)
 for p in (Path(__file__),ROOT/'tt_isaac/mujoco_dd_triangular_integer_runtime_v11.py',ROOT/'tt_isaac/kernels/mujoco_dd_triangular_integer_reader_v10.cpp'):hashes[str(p)]=digest(p)
 for p in (ROOT/'tt_isaac/mujoco_dd_factor_column_dma_runtime_v1.py',ROOT/'tt_isaac/kernels/mujoco_dd_factor_column_dma_writer_v1.cpp',ROOT/'tt_isaac/mujoco_dd_feedback_direction_runtime_v1.py'):hashes[str(p)]=digest(p)
 p=ROOT/'tt_isaac/mujoco_dd_dma_direction_runtime_v1.py';hashes[str(p)]=digest(p)
 p=ROOT/'tt_isaac/kernels/mujoco_dd_triangular_integer_writer_v10.cpp';hashes[str(p)]=digest(p)
 p=root/'dd-triangular-dma-native-v1/native.json';a=read_json(p);assert a['passed'] and closed(a['sources_sha256']);hashes.update(a['sources_sha256']);hashes[str(p)]=digest(p)
 for row in proof['records']:
  p=source/f"case-{row['step']}-{row['state']}.npz"
  with np.load(p) as z:fixtures.append({k:z[k].copy() for k in z.files})
  hashes[str(p)]=digest(p)
 report=dict(passed=False,state='running',sources_sha256=hashes,records=[],trace_allocation_tracking=True,physics_cpu_fallback=False,scope='Native54-pivot factorization plus108 forward/backward steps on recorded raw FP64 SPD matrices and gradients, symmetrized/split on device. No intermediate CPU physics feedback. Rank/failure handling and direct live assembly integration remain unimplemented; Paired alternating-order timing includes DD input/output conversion and compares stable FP64 on identical raw inputs. Output rank metadata is unset; not trajectory or CPU speedup proof.');device=None;traces=[];samples={k:[] for k in ('dd','baseline_dd','factor','solve','pack','guard')}
 with device_lock_path().open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   import torch,ttnn as tt
   from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
   from .generated_runtime import device_only
   from .mujoco_dd_raw_output_runtime_v3 import Pack
   from .mujoco_dd_feedback_direction_runtime_v1 import DeviceDDDirection as BaselineDirection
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
   pack=Pack(device,[*solver.outputs,kernel.status]);baseline=BaselineDirection(device,*slots);guard=DeviceGuardedRawDirection(device,16,pack.raw)
   def run():kernel();solver();pack();guard(*slots,kernel.status)
   functions=[run,lambda:baseline(*slots),kernel,solver,pack,lambda:guard(*slots,kernel.status)]
   with device_only(utils):
    for fn in functions:fn()
    tt.synchronize_device(device)
    for fn in functions:
     trace=tt.begin_trace_capture(device,cq_id=0);fn();tt.end_trace_capture(device,trace,cq_id=0);traces.append(trace)
   for row,v,batch in zip(proof['records'],fixtures,batches):
    for src,dst in zip(batch,slots):tt.copy(src,dst)
    elapsed=0.
    with device_only(utils):
     for repeat in range(4):
      for index in ([0,1] if repeat%2==0 else [1,0]):
       begin=time.perf_counter();tt.execute_trace(device,traces[index],cq_id=0,blocking=True);sample=time.perf_counter()-begin;samples[['dd','baseline_dd'][index]].append(sample)
       if index==0:elapsed+=sample/4
      for index,name in enumerate(('factor','solve','pack','guard'),2):
       begin=time.perf_counter();tt.execute_trace(device,traces[index],cq_id=0,blocking=True);samples[name].append(time.perf_counter()-begin)
    packed=tt.to_torch(pack.raw).numpy().copy().view(np.float64)[:,:54];previous=tt.to_torch(baseline.raw).numpy().copy().view(np.float64)[:,:54];np.testing.assert_allclose(packed,previous,rtol=1e-8,atol=1e-7)
    assert packed.tobytes()==previous.tobytes()
    for candidate,original in zip([*kernel.outputs,kernel.status],[*baseline.factor.outputs,baseline.factor.status]):assert tt.to_torch(candidate).numpy().tobytes()==tt.to_torch(original).numpy().tobytes()
    for candidate,original in zip(solver.outputs,baseline.solve.outputs):assert tt.to_torch(candidate).numpy().tobytes()==tt.to_torch(original).numpy().tobytes()
    raw=[tt.to_torch(x).numpy().copy().astype(np.float64) for x in kernel.outputs];factor=(raw[0]+raw[1]).reshape(16,64,64)[:,:54,:54];lower=np.tril(factor);assert np.isfinite(lower).all() and np.all(np.diagonal(lower,axis1=1,axis2=2)>0.)
    result=[tt.to_torch(x).numpy().copy().astype(np.float64) for x in solver.outputs];native=(result[0]+result[1]).reshape(16,64)[:,:54]
    assert np.array_equal(packed,native)
    assert np.all(tt.to_torch(pack.raw).numpy().copy().view(np.float64)[:,54]==54)
    assert np.all(tt.to_torch(kernel.status).numpy()[:,0]==54)
    assert np.all(tt.to_torch(kernel.status).numpy()[:,3]==0)
    errors=[];residuals=[];directions=[];factor_errors=[]
    for m,g,l,host,out in zip(v['matrix'],v['gradient'],lower,v['factor'],native):
     a=(m+m.T)*.5;expected=np.linalg.solve(a,-g);np.testing.assert_allclose(out,expected,rtol=1e-8,atol=1e-7)
     residual=float(np.linalg.norm(l@l.T-a,np.inf)/np.linalg.norm(a,np.inf));assert residual<1e-10
     errors.append(float(abs(out-expected).max()));residuals.append(residual);factor_errors.append(float(abs(l-np.tril(host)).max()));directions.append(out)
    p=folder/f"case-{row['step']}-{row['state']}.npz";np.savez_compressed(p,factor=factor,native_direction=np.stack(directions));hashes[str(p)]=digest(p)
    report['records'].append(dict(step=row['step'],state=row['state'],maximum_direction_error=max(errors),maximum_factor_error=max(factor_errors),maximum_reconstruction_error=max(residuals),diagnostic_seconds=elapsed));print('DD_SOLVE_CASE',report['records'][-1],flush=True)
   report['phase_samples']=samples;report['phase_mean_seconds']={k:float(np.mean(v)) for k,v in samples.items()};report['phase_median_seconds']={k:float(np.median(v)) for k,v in samples.items()}
   report.update(exact_triangular_hi_lo_and_direction=True,scope='Paired original factor writer-v27 versus column DMA writer-v1, same triangular-v11. Recorded SPD normal cases only. Separate factor/solve/pack/guard trace timings include per-trace dispatch/synchronization, are not additive whole-world throughput. Original numerical assertions retained; exceptional path timing not represented.',passed=True,state='checked',environments=160,pivots=8640,substitution_steps=17280,replays=10)
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:
    for trace in traces:tt.release_trace(device,trace)
    tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})
if __name__=='__main__':main()
