"""Native SFPU arithmetic feasibility with cancellation and exponent variation."""
import os,fcntl,sys,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,write_json,now,device_lock_path
from .decplm_parameter_world import digest

def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';folder=DATA/'decplm/mujoco-adaptive/dd-sfpu-change-reduce-v2';folder.mkdir(exist_ok=True);path=folder/'native.json'
 if path.exists():raise FileExistsError(path)
 sources={}
 for name in ('mujoco_dd_change_reduce_native_v2.py','mujoco_dd_change_runtime.py','kernels/mujoco_dd_change_compute_v1.cpp','kernels/mujoco_dd_change_reader.cpp','kernels/mujoco_dd_change_writer.cpp','mujoco_dd_change_graph.py','mujoco_dd_change_codegen.py','mujoco_dd_reduce_runtime.py','kernels/mujoco_dd_reduce_compute_v1.cpp','kernels/mujoco_dd_reduce_reader.cpp','kernels/mujoco_dd_probe_writer.cpp'):
  p=ROOT/'tt_isaac'/name;sources[str(p)]=digest(p)
 import json
 from .mujoco_g29_status import closed
 reference_folder=DATA/'decplm/mujoco-adaptive/newton-fp64-search-v1';reference_path=reference_folder/'reference.json';reference=json.loads(reference_path.read_text())
 assert reference['passed'] and closed(reference['sources_sha256']);sources[str(reference_path)]=digest(reference_path)
 def split(v):
  hi=v.astype('float32');lo=(v-hi.astype('float64')).astype('float32');return hi.reshape(-1,32),lo.reshape(-1,32)
 versions=[]
 for alpha in [2.**-i for i in range(51)]+[0.]:
  fields=[[] for _ in range(12)]
  for row in reference['records']:
   source=reference_folder/row['file'];assert digest(source)==row['sha256'];sources[str(source)]=digest(source)
   with np.load(source) as v:
    acceleration=v['input_0'].astype('float64')
    value=np.einsum('brj,bj->br',v['input_4'].astype('float64'),acceleration)-v['input_6']
    contacts=value[:,36:].reshape(16,64,3);delta=(alpha*np.einsum('brj,bj->br',v['input_4'].astype('float64'),v['direction'][:,:54]))[:,36:].reshape(16,64,3);mu=v['input_3'][:,:,0].astype('float64')/np.sqrt(v['metadata'][0])
    weights=v['input_5'][:,36:].reshape(16,64,3)
    for dest,arr in zip(fields,[contacts[:,:,i] for i in range(3)]+[delta[:,:,i] for i in range(3)]+[weights[:,:,i] for i in range(3)]+[v['input_3'][:,:,0],v['input_3'][:,:,1],mu]):dest.extend(arr.ravel())
  assert len(fields[0])<=16384
  values=[np.pad(np.array(v),(0,16384-len(v)),constant_values=1. if i>=9 else 0.) for i,v in enumerate(fields)]
  versions.append([part for v in values for part in split(v)])
 arrays=versions[0]
 for i,values in enumerate(versions):
  p=folder/f'inputs-{i}.npz';np.savez_compressed(p,**{f'input_{j}':v for j,v in enumerate(values)});sources[str(p)]=digest(p)
 report=dict(passed=False,state='running',sources_sha256=sources,records=[],scope='Native stable per-environment contact objective change with 64-contact reduction, not full simulator accuracy or speedup.',physics_cpu_fallback=False,trace_allocation_tracking=True);device=None;traces=[]
 with device_lock_path().open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   import torch,ttnn as tt
   from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
   from .generated_runtime import device_only
   from .mujoco_dd_change_runtime import Probe
   from .mujoco_dd_reduce_runtime import Probe as Reduce
   assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=128*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   inputs=[tt.from_torch(torch.from_numpy(v.copy()),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device) for v in arrays];change=Probe(device,inputs)
   reduce_inputs=[tt.empty((256,64),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device) for _ in range(2)];reducer=Reduce(device,reduce_inputs)
   class Pipeline:
    outputs=reducer.outputs
    def __call__(self,operation):
     change(operation)
     for src,dst in zip(change.outputs,reduce_inputs):tt.copy(tt.reshape(src,(256,64)),dst)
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
     fields=[values[i].astype(np.longdouble)+values[i+1].astype(np.longdouble) for i in range(0,24,2)];v=fields[:3];dv=fields[3:6];d=fields[6:9];f0,f1,mu=fields[9:];sc=[mu,f0,f1];u=[a*b for a,b in zip(v,sc)];du=[a*b for a,b in zip(dv,sc)];following=[a+b for a,b in zip(u,du)]
     def region(u):
      n,x,y=u;t=np.sqrt(x*x+y*y);bottom=((t<=0)&(n<0))|((t>0)&(mu*n+t<=0));middle=(t>0)&(n<mu*t)&(mu*n+t>0);return t,bottom,middle,n-mu*t
     ot,ob,om,orr=region(u);nt,nb,nm,nrr=region(following);expected=np.zeros_like(ot)
     for vi,delta,weight in zip(v,dv,d):
      before=np.where(ob,vi,0);after=np.where(nb,vi+delta,0);change=np.where(ob&nb,delta,after-before);expected+=.5*weight*change*(2*before+change)
     denominator=ot+nt;dt=(du[1]*(2*u[1]+du[1])+du[2]*(2*u[2]+du[2]))/np.where(denominator>0,denominator,1)
     before=np.where(om,orr,0);after=np.where(nm,nrr,0);change=np.where(om&nm,du[0]-mu*dt,after-before);dm=d[0]/np.maximum(mu*mu*(1+mu*mu),np.longdouble(1e-15));expected+=.5*dm*change*(2*before+change)
     expected=expected.reshape(256,64).sum(axis=1,keepdims=True)
     error=float(np.max(abs(actual-expected)/np.maximum(abs(expected),1)));relative=float(np.max(abs(actual-expected)/np.maximum(abs(expected),np.longdouble('1e-20'))))
     p=folder/f'change-{case}.npz';np.savez_compressed(p,actual=actual,expected=expected.astype('float64'));sources[str(p)]=digest(p)
     report['records'].append(dict(case=case,alpha=2.**-case if case<51 else 0.,normalized_error=error,relative_error_floor_1e20=relative,nonzero_expected=int(np.count_nonzero(expected)),nonzero_actual=int(np.count_nonzero(actual)),diagnostic_seconds=elapsed));write_json(path,report)
     assert np.isfinite(actual).all() and error<1e-10,(case,error,relative)
     if case==51:assert not np.count_nonzero(actual),'Zero candidate must have exactly zero change'
     for actual_input,wanted in zip(inputs,values):assert tt.to_torch(actual_input).numpy().tobytes()==wanted.tobytes(),'Kernel mutated its input'
   report.update(passed=True,state='checked',pairs_per_operation=851968,input_versions=52,replays=52,inputs_unchanged=True,domains='Actual 160 recorded Newton states at all 52 original candidates: alpha 2^-k for k=0..50 and zero plus zero padding. Stable objective difference kernel directly feeds a native two-FP32 64-contact reduction via on-device reshape/copy; no host physics feedback.')
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:
    for trace in traces:tt.release_trace(device,trace)
    tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})
 print('DD_SFPU_PROBE_PASS',report['records'],flush=True)
if __name__=='__main__':main()
