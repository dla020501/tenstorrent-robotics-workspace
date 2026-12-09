"""Native SFPU arithmetic feasibility with cancellation and exponent variation."""
import os,fcntl,sys,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,write_json,now,device_lock_path
from .decplm_parameter_world import digest

def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';folder=DATA/'decplm/mujoco-adaptive/dd-sfpu-objective-select-v1';folder.mkdir(exist_ok=True);path=folder/'native.json'
 if path.exists():raise FileExistsError(path)
 sources={}
 for name in ('mujoco_dd_objective_select_native.py','mujoco_dd_objective_runtime.py','kernels/mujoco_dd_objective_reader.cpp','kernels/mujoco_dd_objective_writer.cpp','kernels/mujoco_dd_objective_compute_v1.cpp','mujoco_dd_objective_codegen.py','mujoco_dd_objective_graph.py','mujoco_dd_change_graph.py','mujoco_dd_candidate_select_runtime.py','kernels/mujoco_dd_candidate_select_reader.cpp'):
  p=ROOT/'tt_isaac'/name;sources[str(p)]=digest(p)
 import json
 from .mujoco_g29_status import closed
 root=DATA/'decplm/mujoco-adaptive';versions=[];gold_indices=[]
 reports={}
 for name in ('dd-sfpu-change-batched-v1','dd-sfpu-limit-batched-v1','dd-live-mass-terms-v1'):
  p=root/name/'native.json';proof=json.loads(p.read_text());assert proof['passed'] and closed(proof['sources_sha256']);sources.update(proof['sources_sha256']);sources[str(p)]=digest(p);reports[name]=proof
 def split(v):
  hi=v.astype('float32');lo=(v-hi.astype('float64')).astype('float32');return [hi.reshape(32,32),lo.reshape(32,32)]
 for case,row in enumerate(reports['dd-live-mass-terms-v1']['records']):
  with np.load(root/'dd-sfpu-change-batched-v1'/f'change-{case}.npz') as z:contact=z['actual'].reshape(52,16)
  with np.load(root/'dd-sfpu-limit-batched-v1'/f'change-{case}.npz') as z:limit=z['actual'].reshape(52,16)
  with np.load(root/'dd-live-mass-terms-v1'/f"case-{row['step']}-{row['state']}.npz") as z:linear=np.broadcast_to(z['linear'],(52,16));quadratic=np.broadcast_to(z['quadratic'],(52,16))
  alpha=np.broadcast_to(np.array([2.**-i for i in range(51)]+[0.])[:,None],(52,16))
  versions.append([part for v in (contact,limit,linear,quadratic,alpha) for part in split(np.pad(v.ravel(),(0,192)))])
 arrays=versions[0]
 for i,values in enumerate(versions):
  p=folder/f'inputs-{i}.npz';np.savez_compressed(p,**{f'input_{j}':v for j,v in enumerate(values)});sources[str(p)]=digest(p)
 report=dict(passed=False,state='running',sources_sha256=sources,records=[],scope='Native whole objective combination from recorded component outputs. Native DD argmin directly consumes objective outputs; components are still prepared from separate recorded runs, not yet an integrated search.',physics_cpu_fallback=False,trace_allocation_tracking=True);device=None;traces=[]
 with device_lock_path().open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   import torch,ttnn as tt
   from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
   from .generated_runtime import device_only
   from .mujoco_dd_objective_runtime import Probe
   from .mujoco_dd_candidate_select_runtime import Select
   assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=128*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   inputs=[tt.from_torch(torch.from_numpy(v.copy()),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device) for v in arrays];objective=Probe(device,inputs);selector=Select(device,objective.outputs)
   class Pipeline:
    outputs=objective.outputs
    def __call__(self,operation):objective(operation);selector()
   probe=Pipeline()
   uploads=[[tt.from_torch(torch.from_numpy(v.copy()),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device) for v in values] for values in versions]
   for values in uploads:
    for src,dst in zip(values,inputs):tt.copy(src,dst)
   tt.synchronize_device(device)
   for operation,name in [(0,'objective')]:
    with device_only(utils):
     probe(operation);tt.synchronize_device(device);trace=tt.begin_trace_capture(device,cq_id=0);probe(operation);tt.end_trace_capture(device,trace,cq_id=0);traces.append(trace)
    for case,values in enumerate(versions):
     for src,dst in zip(uploads[case],inputs):tt.copy(src,dst)
     with device_only(utils):
      tt.synchronize_device(device);start=time.perf_counter();tt.execute_trace(device,trace,cq_id=0,blocking=True);elapsed=time.perf_counter()-start
     hi,lo=[tt.to_torch(v).numpy().copy() for v in probe.outputs];actual=hi.astype('float64')+lo
     contact,limit,linear,quadratic,alpha=[values[i].astype(np.longdouble)+values[i+1].astype(np.longdouble) for i in range(0,10,2)];expected=contact+limit+alpha*linear+.5*alpha*alpha*quadratic;scale=np.maximum(abs(contact)+abs(limit)+abs(alpha*linear)+abs(.5*alpha*alpha*quadratic),1)
     error=float(np.max(abs(actual-expected)/scale));actual_index=np.argmin(actual.ravel()[:832].reshape(52,16),axis=0);expected_index=np.argmin(expected.ravel()[:832].reshape(52,16),axis=0)
     selected=tt.to_torch(selector.output).numpy().copy();assert np.array_equal(selected[:,2].astype('int64'),expected_index) and not np.count_nonzero(selected[:,4]),selected;assert np.array_equal(selected[:,0],hi.ravel()[expected_index*16+np.arange(16)]) and np.array_equal(selected[:,1],lo.ravel()[expected_index*16+np.arange(16)])
     p=folder/f'{name}-{case}.npz';np.savez_compressed(p,hi=hi,lo=lo,expected=expected.astype('float64'),actual_index=actual_index,expected_index=expected_index,selected=selected);sources[str(p)]=digest(p)
     report['records'].append(dict(case=case,normalized_error=error,index_mismatches=int(np.count_nonzero(actual_index!=expected_index)),diagnostic_seconds=elapsed));write_json(path,report)
     assert np.isfinite(actual).all() and error<5e-13 and np.array_equal(actual_index,expected_index),(case,error)
     assert not np.count_nonzero(actual.ravel()[816:]),'Zero candidate and padding must be exact zero'
     for actual_input,wanted in zip(inputs,values):assert tt.to_torch(actual_input).numpy().tobytes()==wanted.tobytes(),'Kernel mutated its input'
   report.update(passed=True,state='checked',candidate_costs=8320,input_versions=10,replays=10,inputs_unchanged=True,domains='52 candidates x 16 environments x ten recorded states; contact/limit/mass outputs from independent component runs, recombined as fixture inputs.')
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:
    for trace in traces:tt.release_trace(device,trace)
    tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})
 print('DD_SFPU_PROBE_PASS',report['records'],flush=True)
if __name__=='__main__':main()
