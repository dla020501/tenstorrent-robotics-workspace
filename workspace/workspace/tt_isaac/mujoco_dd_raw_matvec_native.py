"""Native SFPU arithmetic feasibility with cancellation and exponent variation."""
import os,fcntl,sys,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,write_json,now,device_lock_path
from .decplm_parameter_world import digest

def main():
 import argparse,json
 parser=argparse.ArgumentParser();parser.add_argument('--kind',choices=['jacobian','mass'],required=True);kind=parser.parse_args().kind
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';folder=DATA/f'decplm/mujoco-adaptive/dd-sfpu-raw-matvec-{kind}-v1';folder.mkdir(exist_ok=True);path=folder/'native.json'
 if path.exists():raise FileExistsError(path)
 sources={}
 for name in ('mujoco_dd_raw_matvec_native.py','mujoco_dd_raw_matvec_runtime.py','kernels/mujoco_dd_raw_matvec_reader.cpp','kernels/mujoco_dd_probe_writer.cpp','kernels/mujoco_dd_dot_compute_v2.cpp'):
  p=ROOT/'tt_isaac'/name;sources[str(p)]=digest(p)
 from .mujoco_g29_status import closed
 reference_folder=DATA/'decplm/mujoco-adaptive/newton-fp64-search-v1';reference_path=reference_folder/'reference.json';reference=json.loads(reference_path.read_text());assert reference['passed'] and closed(reference['sources_sha256']);sources[str(reference_path)]=digest(reference_path)
 versions=[];labels=[]
 def split(v):
  hi=v.astype('float32');lo=(v-hi.astype('float64')).astype('float32');return [hi,lo]
 for row in reference['records']:
  source=reference_folder/row['file'];assert digest(source)==row['sha256'];sources[str(source)]=digest(source)
  with np.load(source) as v:
   matrix=v['input_4' if kind=='jacobian' else 'input_1'].astype('float64');nrow=matrix.shape[1];left=np.pad(matrix,((0,0),(0,0),(0,10))).reshape(-1,64)
   vectors=[v['input_0'].astype('float64') if kind=='jacobian' else v['input_0'].astype('float64')-v['free'].astype('float64'),v['direction'][:,:54]]
   for index,vector in enumerate(vectors):
    right=np.pad(vector,((0,0),(0,10)));right[:,54]=54.;right[:,55:]=np.nan;versions.append([*split(left),right.view('uint32')]);labels.append(dict(step=row['step'],state=row['state'],operand='direction' if index else 'acceleration' if kind=='jacobian' else 'acceleration_minus_free'))
 arrays=versions[0]
 for i,values in enumerate(versions):
  p=folder/f'inputs-{i}.npz';np.savez_compressed(p,**{f'input_{j}':v for j,v in enumerate(values)});sources[str(p)]=digest(p)
 report=dict(passed=False,state='running',sources_sha256=sources,records=[],scope='Native DD dot products for recorded Jacobian/mass matrices; raw FP64 vectors converted to two-FP32 and broadcast inside the NPU dataflow reader; not complete device-side search preparation.',physics_cpu_fallback=False,trace_allocation_tracking=True);device=None;traces=[]
 with device_lock_path().open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   import torch,ttnn as tt
   from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
   from .generated_runtime import device_only
   from .mujoco_dd_raw_matvec_runtime import Probe
   assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=128*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   inputs=[tt.from_torch(torch.from_numpy(v.copy()),dtype=tt.uint32 if v.dtype==np.uint32 else tt.float32,layout=tt.ROW_MAJOR_LAYOUT if v.dtype==np.uint32 else tt.TILE_LAYOUT,device=device) for v in arrays];probe=Probe(device,inputs)
   uploads=[[tt.from_torch(torch.from_numpy(v.copy()),dtype=tt.uint32 if v.dtype==np.uint32 else tt.float32,layout=tt.ROW_MAJOR_LAYOUT if v.dtype==np.uint32 else tt.TILE_LAYOUT,device=device) for v in values] for values in versions]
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
     left=values[0].astype(np.longdouble)+values[1].astype(np.longdouble);vector=values[2].view('float64').astype(np.longdouble).copy();vector[:,54:]=0.;right=np.repeat(vector[:16],left.shape[0]//16,axis=0);represented=left*right;expected=represented.sum(axis=1,keepdims=True);scale=np.maximum(abs(represented).sum(axis=1,keepdims=True),1)
     error=float(np.max(abs(actual-expected)/scale));p=folder/f'{name}-{case}.npz';np.savez_compressed(p,hi=hi,lo=lo,expected=expected.astype('float64'));sources[str(p)]=digest(p)
     report['records'].append(dict(operation=name,case=case,**labels[case],normalized_error=error,max_absolute_error=float(np.max(abs(actual-expected))),diagnostic_seconds=elapsed));write_json(path,report)
     assert np.isfinite(actual).all() and error<5e-13,(name,case,error,actual[:3],expected[:3])
     for actual_input,wanted in zip(inputs,values):assert tt.to_torch(actual_input).numpy().tobytes()==wanted.tobytes(),'Kernel mutated its input'
   report.update(passed=True,state='checked',dot_products=len(versions)*arrays[0].shape[0],input_versions=len(versions),replays=len(versions),inputs_unchanged=True,domains=f'All 54 columns of actual {kind} matrices for 160 recorded environments, zero padded to 64; acceleration and direction operands.')
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:
    for trace in traces:tt.release_trace(device,trace)
    tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})
 print('DD_SFPU_PROBE_PASS',report['records'],flush=True)
if __name__=='__main__':main()
