"""Native SFPU arithmetic feasibility with cancellation and exponent variation."""
import os,fcntl,sys,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,write_json,now,device_lock_path
from .decplm_parameter_world import digest

def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';folder=DATA/'decplm/mujoco-adaptive/dd-sfpu-contact-v4';folder.mkdir(exist_ok=True);path=folder/'native.json'
 if path.exists():raise FileExistsError(path)
 sources={}
 for name in ('mujoco_dd_contact_native_v4.py','mujoco_dd_contact_runtime_v2.py','kernels/mujoco_dd_contact_compute_v2.cpp','kernels/mujoco_dd_contact_reader_v2.cpp','kernels/mujoco_dd_contact_writer_v2.cpp','mujoco_dd_contact_graph_v2.py','mujoco_dd_contact_codegen_v2.py'):
  p=ROOT/'tt_isaac'/name;sources[str(p)]=digest(p)
 rng=np.random.default_rng(20261021)
 n=rng.normal(size=16384)*np.exp2(rng.integers(-10,11,16384));t=abs(rng.normal(size=16384))*np.exp2(rng.integers(-10,11,16384));mu=rng.uniform(.1,2.,16384)
 for i in range(4096):
  t[i]=2.**(i%21-10);mu[i]=.5 if i%2 else 2.;n[i]=(-t[i]/mu[i] if i%4<2 else mu[i]*t[i]);n[i]+=(-1 if i%3==0 else 1 if i%3==1 else 0)*abs(n[i])*2.**-45
 t[4096:4100]=0.;n[4096:4100]=[-1.,0.,1.,-2.**-45]
 weights=[rng.uniform(0,1e6,16384) for _ in range(3)]
 for w in weights:w[8192:9216]=0.
 fields=[n/mu,t,np.zeros_like(t),*weights,np.ones_like(t),np.ones_like(t),mu]
 def split(v):
  hi=v.astype('float32');lo=(v-hi.astype('float64')).astype('float32');return hi.reshape(-1,32),lo.reshape(-1,32)
 arrays=[part for v in fields for part in split(v)]
 versions=[arrays,[v[::-1].copy() for v in arrays],[v*(32. if i<6 else 1.) for i,v in enumerate(arrays)]]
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
   report.update(passed=True,state='checked',pairs_per_operation=49152,input_versions=3,replays=3,inputs_unchanged=True,domains='Synthetic finite contacts: exact cone boundaries and 2^-45 perturbations, zero tangent length, zero weights, varied weights and scaled inputs. Tangent y=0.')
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:
    for trace in traces:tt.release_trace(device,trace)
    tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})
 print('DD_SFPU_PROBE_PASS',report['records'],flush=True)
if __name__=='__main__':main()
