"""Native SFPU arithmetic feasibility with cancellation and exponent variation."""
import os,fcntl,sys,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,write_json,now,device_lock_path
from .decplm_parameter_world import digest

def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';folder=DATA/'decplm/mujoco-adaptive/dd-sfpu-limit-batched-v1';folder.mkdir(exist_ok=True);path=folder/'native.json'
 if path.exists():raise FileExistsError(path)
 sources={}
 for name in ('mujoco_dd_limit_batched_native.py','mujoco_dd_limit_runtime.py','kernels/mujoco_dd_limit_compute_v1.cpp','kernels/mujoco_dd_limit_reader.cpp','kernels/mujoco_dd_limit_writer.cpp','mujoco_dd_change_graph.py','mujoco_dd_limit_codegen.py','mujoco_dd_limit_graph.py','mujoco_dd_reduce_runtime.py','kernels/mujoco_dd_reduce_compute_v1.cpp','kernels/mujoco_dd_reduce_reader.cpp','kernels/mujoco_dd_probe_writer.cpp'):
  p=ROOT/'tt_isaac'/name;sources[str(p)]=digest(p)
 import json
 from .mujoco_g29_status import closed
 reference_folder=DATA/'decplm/mujoco-adaptive/newton-fp64-search-v1';reference_path=reference_folder/'reference.json';reference=json.loads(reference_path.read_text())
 assert reference['passed'] and closed(reference['sources_sha256']);sources[str(reference_path)]=digest(reference_path)
 def split(v):
  hi=v.astype('float32');lo=(v-hi.astype('float64')).astype('float32');return hi.reshape(-1,32),lo.reshape(-1,32)
 versions=[]
 for row in reference['records']:
  fields=[[] for _ in range(5)];source=reference_folder/row['file'];assert digest(source)==row['sha256'];sources[str(source)]=digest(source)
  with np.load(source) as v:
   assert int(v['metadata'][3])==50
   ja=np.einsum('brj,bj->br',v['input_4'].astype('float64'),v['input_0'].astype('float64'))[:,:36];jd=np.einsum('brj,bj->br',v['input_4'].astype('float64'),v['direction'][:,:54])[:,:36]
   for alpha in [2.**-i for i in range(51)]+[0.]:
    for dest,arr in zip(fields,(ja,v['input_6'][:,:36],jd,v['input_5'][:,:36],np.full((16,36),alpha))):dest.extend(np.pad(arr,((0,0),(0,28))).ravel())
  assert len(fields[0])==53248
  versions.append([part for value in fields for part in split(np.array(value))])
 arrays=versions[0]
 for i,values in enumerate(versions):
  p=folder/f'inputs-{i}.npz';np.savez_compressed(p,**{f'input_{j}':v for j,v in enumerate(values)});sources[str(p)]=digest(p)
 report=dict(passed=False,state='running',sources_sha256=sources,records=[],scope='Native stable joint-limit objective change with 36 rows padded to 64, not full simulator accuracy or speedup.',physics_cpu_fallback=False,trace_allocation_tracking=True);device=None;traces=[]
 with device_lock_path().open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   import torch,ttnn as tt
   from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
   from .generated_runtime import device_only
   from .mujoco_dd_limit_runtime import Probe
   from .mujoco_dd_reduce_runtime import Probe as Reduce
   assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=128*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   inputs=[tt.from_torch(torch.from_numpy(v.copy()),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device) for v in arrays];change=Probe(device,inputs)
   reduce_inputs=[tt.empty((832,64),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device) for _ in range(2)];reducer=Reduce(device,reduce_inputs)
   class Pipeline:
    outputs=reducer.outputs
    def __call__(self,operation):
     change(operation)
     for src,dst in zip(change.outputs,reduce_inputs):tt.copy(tt.reshape(src,(832,64)),dst)
     return reducer(0)
   probe=Pipeline()
   uploads=[[tt.from_torch(torch.from_numpy(v.copy()),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device) for v in values] for values in versions]
   for values in uploads:
    for src,dst in zip(values,inputs):tt.copy(src,dst)
   tt.synchronize_device(device)
   for operation,name in [(0,'region')]:
    with device_only(utils):
     probe(operation);tt.synchronize_device(device);trace=tt.begin_trace_capture(device,cq_id=0);probe(operation);tt.end_trace_capture(device,trace,cq_id=0);traces.append(trace)
    for case,values in enumerate(versions):
     for src,dst in zip(uploads[case],inputs):tt.copy(src,dst)
     with device_only(utils):
      tt.synchronize_device(device);start=time.perf_counter();tt.execute_trace(device,trace,cq_id=0,blocking=True);elapsed=time.perf_counter()-start
     parts=[tt.to_torch(v).numpy().copy() for v in probe.outputs];actual=parts[0].astype('float64')+parts[1]
     ja,target,jd,weight,alpha=[values[i].astype(np.longdouble)+values[i+1].astype(np.longdouble) for i in range(0,10,2)];value=ja-target;delta=alpha*jd;following=value+delta;before=np.minimum(value,0);after=np.minimum(following,0);change=np.where((value<0)&(following<0),delta,after-before);expected=.5*weight*change*(2*before+change)
     expected=expected.reshape(832,64).sum(axis=1,keepdims=True)
     error=float(np.max(abs(actual-expected)/np.maximum(abs(expected),1)));relative=float(np.max(abs(actual-expected)/np.maximum(abs(expected),np.longdouble('1e-20'))))
     p=folder/f'change-{case}.npz';np.savez_compressed(p,actual=actual,expected=expected.astype('float64'));sources[str(p)]=digest(p)
     report['records'].append(dict(case=case,normalized_error=error,relative_error_floor_1e20=relative,nonzero_expected=int(np.count_nonzero(expected)),nonzero_actual=int(np.count_nonzero(actual)),diagnostic_seconds=elapsed));write_json(path,report)
     assert np.isfinite(actual).all() and error<1e-10,(case,error,relative)
     assert not np.count_nonzero(actual.reshape(52,16)[-1]),'Zero candidate must have exactly zero change'
     for actual_input,wanted in zip(inputs,values):assert tt.to_torch(actual_input).numpy().tobytes()==wanted.tobytes(),'Kernel mutated its input'
   report.update(passed=True,state='checked',padded_limit_evaluations=532480,input_versions=10,replays=10,candidates_per_launch=52,environments_per_launch=16,inputs_unchanged=True,domains='All 52 original candidate alphas batched concurrently for 16 environments per launch; ten recorded Newton states. Stable joint-limit objective difference kernel directly feeds a native two-FP32 64-row reduction via on-device reshape/copy; no host physics feedback.')
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:
    for trace in traces:tt.release_trace(device,trace)
    tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})
 print('DD_SFPU_PROBE_PASS',report['records'],flush=True)
if __name__=='__main__':main()
