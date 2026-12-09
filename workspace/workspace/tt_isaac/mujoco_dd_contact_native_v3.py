"""Native SFPU arithmetic feasibility with cancellation and exponent variation."""
import os,fcntl,sys,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,write_json,now,device_lock_path
from .decplm_parameter_world import digest

def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';folder=DATA/'decplm/mujoco-adaptive/dd-sfpu-contact-v3';folder.mkdir(exist_ok=True);path=folder/'native.json'
 if path.exists():raise FileExistsError(path)
 sources={}
 for name in ('mujoco_dd_contact_native_v3.py','mujoco_dd_contact_runtime_v2.py','kernels/mujoco_dd_contact_compute_v2.cpp','kernels/mujoco_dd_contact_reader_v2.cpp','kernels/mujoco_dd_contact_writer_v2.cpp','mujoco_dd_contact_graph_v2.py','mujoco_dd_contact_codegen_v2.py'):
  p=ROOT/'tt_isaac'/name;sources[str(p)]=digest(p)
 import json
 from .mujoco_g29_status import closed
 reference_folder=DATA/'decplm/mujoco-adaptive/newton-fp64-search-v1';reference_path=reference_folder/'reference.json';reference=json.loads(reference_path.read_text())
 assert reference['passed'] and closed(reference['sources_sha256']);sources[str(reference_path)]=digest(reference_path)
 def split(v):
  hi=v.astype('float32');lo=(v-hi.astype('float64')).astype('float32');return hi.reshape(-1,32),lo.reshape(-1,32)
 versions=[]
 for alpha in (0.,1.,2.**-26):
  fields=[[] for _ in range(9)]
  for row in reference['records']:
   source=reference_folder/row['file'];assert digest(source)==row['sha256'];sources[str(source)]=digest(source)
   with np.load(source) as v:
    acceleration=v['input_0'].astype('float64')+alpha*v['direction'][:,:54]
    value=np.einsum('brj,bj->br',v['input_4'].astype('float64'),acceleration)-v['input_6']
    contacts=value[:,36:].reshape(16,64,3);mu=v['input_3'][:,:,0].astype('float64')/np.sqrt(v['metadata'][0])
    weights=v['input_5'][:,36:].reshape(16,64,3)
    for dest,arr in zip(fields,[contacts[:,:,i] for i in range(3)]+[weights[:,:,i] for i in range(3)]+[v['input_3'][:,:,0],v['input_3'][:,:,1],mu]):dest.extend(arr.ravel())
  assert len(fields[0])<=16384
  values=[np.pad(np.array(v),(0,16384-len(v)),constant_values=1. if i>=6 else 0.) for i,v in enumerate(fields)]
  versions.append([part for v in values for part in split(v)])
 arrays=versions[0]
 for i,values in enumerate(versions):
  p=folder/f'inputs-{i}.npz';np.savez_compressed(p,**{f'input_{j}':v for j,v in enumerate(values)});sources[str(p)]=digest(p)
 report=dict(passed=False,state='running',sources_sha256=sources,records=[],scope='Native full per-contact force and cost component, not full simulator accuracy or speedup.',physics_cpu_fallback=False,trace_allocation_tracking=True);device=None;traces=[]
 with device_lock_path().open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   import torch,ttnn as tt
   from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
   from .generated_runtime import device_only
   from .mujoco_dd_contact_runtime_v2 import Probe
   assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=128*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   inputs=[tt.from_torch(torch.from_numpy(v.copy()),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device) for v in arrays];probe=Probe(device,inputs)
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
     parts=[tt.to_torch(v).numpy().copy() for v in probe.outputs];actual=[parts[i].astype('float64')+parts[i+1] for i in range(0,12,2)]
     v0,v1,v2,d0,d1,d2,f0,f1,mu=[values[i].astype(np.longdouble)+values[i+1].astype(np.longdouble) for i in range(0,18,2)]
     n=v0*mu;x=v1*f0;y=v2*f1;t=np.sqrt(x*x+y*y);bottom=((t<=0)&(n<0))|((t>0)&(mu*n+t<=0));middle=(t>0)&(n<mu*t)&(mu*n+t>0)
     dm=d0/np.maximum(mu*mu*(1+mu*mu),np.longdouble(1e-15));residual=n-mu*t;normal=-dm*residual*mu;tangent=-normal/np.where(t>0,t,1)
     expected=[np.where(bottom,-d0*v0,0)+np.where(middle,normal,0),np.where(bottom,-d1*v1,0)+np.where(middle,tangent*x*f0,0),np.where(bottom,-d2*v2,0)+np.where(middle,tangent*y*f1,0),.5*(np.where(bottom,d0*v0*v0+d1*v1*v1+d2*v2*v2,0)+np.where(middle,dm*residual*residual,0)),bottom,middle]
     errors=[float(np.max(abs(a-e)/np.maximum(abs(e),1))) for a,e in zip(actual[:4],expected[:4])]
     mismatches=int(np.count_nonzero(actual[4]!=bottom)+np.count_nonzero(actual[5]!=middle))
     p=folder/f'contact-{case}.npz';np.savez_compressed(p,actual=np.stack(actual),expected=np.stack(expected).astype('float64'));sources[str(p)]=digest(p)
     report['records'].append(dict(case=case,normalized_errors=errors,flag_mismatches=mismatches,diagnostic_seconds=elapsed));write_json(path,report)
     assert all(np.isfinite(a).all() for a in actual) and max(errors)<1e-10 and mismatches==0,(case,errors,mismatches)
     for actual_input,wanted in zip(inputs,values):assert tt.to_torch(actual_input).numpy().tobytes()==wanted.tobytes(),'Kernel mutated its input'
   report.update(passed=True,state='checked',pairs_per_operation=49152,input_versions=3,replays=3,inputs_unchanged=True,domains='Actual 160 recorded Newton contact states at alpha 0,1,2^-26, zero padding. Force, cost, norm and region fused in one 93-node kernel with on-chip intermediates.')
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:
    for trace in traces:tt.release_trace(device,trace)
    tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})
 print('DD_SFPU_PROBE_PASS',report['records'],flush=True)
if __name__=='__main__':main()
