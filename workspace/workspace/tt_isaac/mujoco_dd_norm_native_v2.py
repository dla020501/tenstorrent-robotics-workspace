"""Native SFPU arithmetic feasibility with cancellation and exponent variation."""
import os,fcntl,sys,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,write_json,now,device_lock_path
from .decplm_parameter_world import digest

def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';folder=DATA/'decplm/mujoco-adaptive/dd-sfpu-norm-v2';folder.mkdir(exist_ok=True);path=folder/'native.json'
 if path.exists():raise FileExistsError(path)
 sources={}
 for name in ('mujoco_dd_norm_native_v2.py','mujoco_dd_fused_runtime_v2.py','kernels/mujoco_dd_probe_reader.cpp','kernels/mujoco_dd_probe_writer.cpp','kernels/mujoco_dd_fused_compute_v2.cpp'):
  p=ROOT/'tt_isaac'/name;sources[str(p)]=digest(p)
 import json
 from .mujoco_g29_status import closed
 reference_folder=DATA/'decplm/mujoco-adaptive/newton-fp64-search-v1'
 reference_path=reference_folder/'reference.json';reference=json.loads(reference_path.read_text())
 assert reference['passed'] and closed(reference['sources_sha256'])
 sources[str(reference_path)]=digest(reference_path)
 pairs=[]
 for alpha in (0.,1.,2.**-26):
  xs=[];ys=[]
  for row in reference['records']:
   source=reference_folder/row['file'];assert digest(source)==row['sha256'];sources[str(source)]=digest(source)
   with np.load(source) as v:
    acceleration=v['input_0'].astype('float64')+alpha*v['direction'][:,:54]
    value=np.einsum('brj,bj->br',v['input_4'].astype('float64'),acceleration)-v['input_6']
    tangent=value[:,36:].reshape(16,64,3)[:,:,1:]*v['input_3'][:,:,:2]
    xs.extend(tangent[:,:,0].ravel());ys.extend(tangent[:,:,1].ravel())
  assert len(xs)<=16384
  pairs.append((np.pad(np.array(xs),(0,16384-len(xs))),np.pad(np.array(ys),(0,16384-len(ys)))))
 x,y=pairs[0]
 def split(v):
  hi=v.astype('float32');lo=(v-hi.astype('float64')).astype('float32');return hi.reshape(-1,32),lo.reshape(-1,32)
 arrays=[*split(x),*split(y)];a=arrays[0].astype('float64')+arrays[1];b=arrays[2].astype('float64')+arrays[3]
 np.savez_compressed(folder/'inputs.npz',xh=arrays[0],xl=arrays[1],yh=arrays[2],yl=arrays[3]);sources[str(folder/'inputs.npz')]=digest(folder/'inputs.npz')
 report=dict(passed=False,state='running',sources_sha256=sources,records=[],scope='Contact tangent norms from 160 recorded Newton states at alpha 0, 1 and 2^-26, plus zero padding. Not full solver or speedup.',physics_cpu_fallback=False,trace_allocation_tracking=True);device=None;traces=[]
 with device_lock_path().open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   import torch,ttnn as tt
   from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
   from .generated_runtime import device_only
   from .mujoco_dd_fused_runtime_v2 import Probe
   assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=128*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   inputs=[tt.from_torch(torch.from_numpy(v.copy()),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device) for v in arrays];probe=Probe(device,inputs)
   versions=[[*split(x),*split(y)] for x,y in pairs]
   uploads=[[tt.from_torch(torch.from_numpy(v.copy()),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device) for v in values] for values in versions]
   for values in uploads:
    for src,dst in zip(values,inputs):tt.copy(src,dst)
   tt.synchronize_device(device)
   for operation,name in [(7,'norm')]:
    with device_only(utils):
     probe(operation);tt.synchronize_device(device);trace=tt.begin_trace_capture(device,cq_id=0);probe(operation);tt.end_trace_capture(device,trace,cq_id=0);traces.append(trace)
    for case,values in enumerate(versions):
     for src,dst in zip(uploads[case],inputs):tt.copy(src,dst)
     with device_only(utils):
      tt.synchronize_device(device);start=time.perf_counter();tt.execute_trace(device,trace,cq_id=0,blocking=True);elapsed=time.perf_counter()-start
     hi,lo=[tt.to_torch(v).numpy().copy() for v in probe.outputs];actual=hi.astype('float64')+lo
     a=values[0].astype('float64')+values[1];b=values[2].astype('float64')+values[3]
     expected=np.sqrt(a*a+b*b);scale=np.maximum(expected,1e-30)
     error=float(np.max(abs(actual-expected)/scale));p=folder/f'{name}-{case}.npz';np.savez_compressed(p,hi=hi,lo=lo,expected=expected);sources[str(p)]=digest(p)
     report['records'].append(dict(operation=name,case=case,normalized_error=error,diagnostic_seconds=elapsed));write_json(path,report)
     if operation==0:assert hi.tobytes()==values[0].tobytes() and lo.tobytes()==values[1].tobytes(),'Identity lost FP32 mantissa/layout'
     assert np.isfinite(actual).all() and error<5e-13,(name,case,error)
     for actual_input,wanted in zip(inputs,values):assert tt.to_torch(actual_input).numpy().tobytes()==wanted.tobytes(),'Kernel mutated its input'
   report.update(passed=True,state='checked',pairs_per_operation=49152,input_versions=3,replays=3,inputs_unchanged=True,domains='Finite two-FP32 values; Euclidean tangent norm sqrt(a*a+b*b), magnitude/exponent range from inputs.npz and fixed replay transforms.')
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:
    for trace in traces:tt.release_trace(device,trace)
    tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})
 print('DD_SFPU_PROBE_PASS',report['records'],flush=True)
if __name__=='__main__':main()
