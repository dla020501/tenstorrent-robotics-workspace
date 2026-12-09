"""Native SFPU arithmetic feasibility with cancellation and exponent variation."""
import os,fcntl,sys,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,write_json,now,device_lock_path
from .decplm_parameter_world import digest

def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';folder=DATA/'decplm/mujoco-adaptive/dd-sfpu-fused-v3';folder.mkdir(exist_ok=True);path=folder/'native.json'
 if path.exists():raise FileExistsError(path)
 sources={}
 for name in ('mujoco_dd_fused_native_v3.py','mujoco_dd_fused_runtime.py','kernels/mujoco_dd_probe_reader.cpp','kernels/mujoco_dd_probe_writer.cpp','kernels/mujoco_dd_fused_compute_v1.cpp'):
  p=ROOT/'tt_isaac'/name;sources[str(p)]=digest(p)
 rng=np.random.default_rng(20261020);x=rng.uniform(-1,1,16384)*np.exp2(rng.integers(-40,41,16384));y=rng.uniform(-1,1,16384)*np.exp2(rng.integers(-40,41,16384));y[:2048]=-x[:2048]+np.spacing(x[:2048])*32
 x[2048:2052]=[2**24,1.,-1.,0.];y[2048:2052]=[1.,-1.+2**-30,1.+2**-25,0.]
 x=abs(x);y[y==0.]=1.
 def split(v):
  hi=v.astype('float32');lo=(v-hi.astype('float64')).astype('float32');return hi.reshape(-1,32),lo.reshape(-1,32)
 arrays=[*split(x),*split(y)];a=arrays[0].astype('float64')+arrays[1];b=arrays[2].astype('float64')+arrays[3]
 np.savez_compressed(folder/'inputs.npz',xh=arrays[0],xl=arrays[1],yh=arrays[2],yl=arrays[3]);sources[str(folder/'inputs.npz')]=digest(folder/'inputs.npz')
 report=dict(passed=False,state='running',sources_sha256=sources,records=[],scope='Finite SFPU primitive feasibility only, not simulator accuracy or speedup.',physics_cpu_fallback=False,trace_allocation_tracking=True);device=None;traces=[]
 with device_lock_path().open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   import torch,ttnn as tt
   from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
   from .generated_runtime import device_only
   from .mujoco_dd_fused_runtime import Probe
   assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=128*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   inputs=[tt.from_torch(torch.from_numpy(v.copy()),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device) for v in arrays];probe=Probe(device,inputs)
   versions=[arrays,[v[::-1].copy() for v in arrays],[v*(32. if i<2 else .125) for i,v in enumerate(arrays)]]
   uploads=[[tt.from_torch(torch.from_numpy(v.copy()),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device) for v in values] for values in versions]
   for values in uploads:
    for src,dst in zip(values,inputs):tt.copy(src,dst)
   tt.synchronize_device(device)
   for operation,name in enumerate(('identity','sum','product','quotient','sqrt')):
    with device_only(utils):
     probe(operation);tt.synchronize_device(device);trace=tt.begin_trace_capture(device,cq_id=0);probe(operation);tt.end_trace_capture(device,trace,cq_id=0);traces.append(trace)
    for case,values in enumerate(versions):
     for src,dst in zip(uploads[case],inputs):tt.copy(src,dst)
     with device_only(utils):
      tt.synchronize_device(device);start=time.perf_counter();tt.execute_trace(device,trace,cq_id=0,blocking=True);elapsed=time.perf_counter()-start
     hi,lo=[tt.to_torch(v).numpy().copy() for v in probe.outputs];actual=hi.astype('float64')+lo
     a=values[0].astype('float64')+values[1];b=values[2].astype('float64')+values[3]
     expected=[a,a+b,a*b,a/b,np.sqrt(a)][operation];scale=[np.maximum(abs(a),1e-30),np.maximum(abs(a)+abs(b),1e-30),np.maximum(abs(a*b),1e-30),np.maximum(abs(a/b),1e-30),np.maximum(np.sqrt(a),1e-30)][operation]
     error=float(np.max(abs(actual-expected)/scale));p=folder/f'{name}-{case}.npz';np.savez_compressed(p,hi=hi,lo=lo,expected=expected);sources[str(p)]=digest(p)
     report['records'].append(dict(operation=name,case=case,normalized_error=error,diagnostic_seconds=elapsed));write_json(path,report)
     if operation==0:assert hi.tobytes()==values[0].tobytes() and lo.tobytes()==values[1].tobytes(),'Identity lost FP32 mantissa/layout'
     assert np.isfinite(actual).all() and error<5e-13,(name,case,error)
     for actual_input,wanted in zip(inputs,values):assert tt.to_torch(actual_input).numpy().tobytes()==wanted.tobytes(),'Kernel mutated its input'
   report.update(passed=True,state='checked',pairs_per_operation=49152,input_versions=3,replays=15,inputs_unchanged=True,domains='Finite two-FP32 values; nonzero division denominator and nonnegative sqrt input, magnitude/exponent range from inputs.npz and fixed replay transforms.')
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:
    for trace in traces:tt.release_trace(device,trace)
    tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})
 print('DD_SFPU_PROBE_PASS',report['records'],flush=True)
if __name__=='__main__':main()
