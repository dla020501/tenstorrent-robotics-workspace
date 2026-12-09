"""Native SFPU arithmetic feasibility with cancellation and exponent variation."""
import os,fcntl,sys,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,write_json,now,device_lock_path
from .decplm_parameter_world import digest

def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';folder=DATA/'decplm/mujoco-adaptive/dd-sfpu-dot-v2';folder.mkdir(exist_ok=True);path=folder/'native.json'
 if path.exists():raise FileExistsError(path)
 sources={}
 for name in ('mujoco_dd_dot_native_v2.py','mujoco_dd_dot_runtime_v2.py','kernels/mujoco_dd_dot_reader.cpp','kernels/mujoco_dd_probe_writer.cpp','kernels/mujoco_dd_dot_compute_v2.cpp'):
  p=ROOT/'tt_isaac'/name;sources[str(p)]=digest(p)
 rng=np.random.default_rng(20261021);x=rng.uniform(-1,1,16384)*np.exp2(rng.integers(-40,41,16384));x[:64]=np.arange(1,65);x[64:128]=np.tile([2.**40+1.,-2.**40+1.],32);x[128:192]=0.
 hi=x.astype('float32');lo=(x-hi.astype('float64')).astype('float32');arrays=[hi.reshape(-1,64),lo.reshape(-1,64)]
 y=rng.uniform(-1,1,16384)*np.exp2(rng.integers(-20,21,16384));y[:192]=1.;yh=y.astype('float32');yl=(y-yh.astype('float64')).astype('float32');arrays.extend([yh.reshape(-1,64),yl.reshape(-1,64)])
 np.savez_compressed(folder/'inputs.npz',**{f'input_{i}':v for i,v in enumerate(arrays)});sources[str(folder/'inputs.npz')]=digest(folder/'inputs.npz')
 report=dict(passed=False,state='running',sources_sha256=sources,records=[],scope='Finite SFPU primitive feasibility only, not simulator accuracy or speedup.',physics_cpu_fallback=False,trace_allocation_tracking=True);device=None;traces=[]
 with device_lock_path().open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   import torch,ttnn as tt
   from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
   from .generated_runtime import device_only
   from .mujoco_dd_dot_runtime_v2 import Probe
   assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=128*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   inputs=[tt.from_torch(torch.from_numpy(v.copy()),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device) for v in arrays];probe=Probe(device,inputs)
   versions=[arrays,[v[::-1].copy() for v in arrays],[v*32. for v in arrays]]
   uploads=[[tt.from_torch(torch.from_numpy(v.copy()),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device) for v in values] for values in versions]
   for values in uploads:
    for src,dst in zip(values,inputs):tt.copy(src,dst)
   tt.synchronize_device(device)
   for operation,name in [(0,'dot64')]:
    with device_only(utils):
     probe(operation);tt.synchronize_device(device);trace=tt.begin_trace_capture(device,cq_id=0);probe(operation);tt.end_trace_capture(device,trace,cq_id=0);traces.append(trace)
    for case,values in enumerate(versions):
     for src,dst in zip(uploads[case],inputs):tt.copy(src,dst)
     with device_only(utils):
      tt.synchronize_device(device);start=time.perf_counter();tt.execute_trace(device,trace,cq_id=0,blocking=True);elapsed=time.perf_counter()-start
     hi,lo=[tt.to_torch(v).numpy().copy() for v in probe.outputs];actual=hi.astype('float64')+lo
     represented=(values[0].astype(np.longdouble)+values[1].astype(np.longdouble))*(values[2].astype(np.longdouble)+values[3].astype(np.longdouble));expected=represented.sum(axis=1,keepdims=True);scale=np.maximum(abs(represented).sum(axis=1,keepdims=True),1)
     error=float(np.max(abs(actual-expected)/scale));p=folder/f'{name}-{case}.npz';np.savez_compressed(p,hi=hi,lo=lo,expected=expected.astype('float64'));sources[str(p)]=digest(p)
     report['records'].append(dict(operation=name,case=case,normalized_error=error,diagnostic_seconds=elapsed));write_json(path,report)
     assert np.isfinite(actual).all() and error<5e-13,(name,case,error,actual[:3],expected[:3])
     for actual_input,wanted in zip(inputs,values):assert tt.to_torch(actual_input).numpy().tobytes()==wanted.tobytes(),'Kernel mutated its input'
   report.update(passed=True,state='checked',values_summed=49152,input_versions=3,replays=3,inputs_unchanged=True,domains='256 rows of 64 finite two-FP32 operands, signed exponent variation and exact cancellation cases; three input versions.')
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:
    for trace in traces:tt.release_trace(device,trace)
    tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})
 print('DD_SFPU_PROBE_PASS',report['records'],flush=True)
if __name__=='__main__':main()
