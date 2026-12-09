"""Paired full mass-factor graph comparison on distinct physical inputs."""
import os,sys,fcntl,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';root=DATA/'decplm';folder=root/'mujoco-adaptive/mass-factor-edges-v2';folder.mkdir(exist_ok=True);path=folder/'native.json'
 if path.exists():raise FileExistsError(path)
 p=root/'mujoco-adaptive/factor-m-fixtures-v1/reference.json';proof=read_json(p);assert proof['passed'] and closed(proof['sources_sha256']);sources={**proof['sources_sha256'],str(p):digest(p),str(Path(__file__)):digest(__file__)}
 graph=root/'parameterized-core/batch16-opt-v2/factor_m/codegen/graph_0';sources[str(graph/'main.py')]=digest(graph/'main.py')
 for p in [ROOT/'tt_isaac/mujoco_mass_factor_runtime_v3.py',*[ROOT/f'tt_isaac/kernels/mujoco_mass_factor_{name}_v3.cpp' for name in ('reader','writer','compute')]]:sources[str(p)]=digest(p)
 fixtures=[]
 for row in proof['records']:
  with np.load(root/'mujoco-adaptive/factor-m-fixtures-v1'/row['file']) as z:fixtures.append(z['mass'].copy())
 cases=[]
 def add(name,m):cases.append((name,np.asarray(m,np.float32)))
 add('identity',np.eye(54));add('zero',np.zeros((54,54)));add('negative_identity',-np.eye(54))
 for scale in (1e-30,1e-12,1e-6,1.,1e6,1e12,1e30):add('scaled_identity_'+str(scale),np.eye(54)*scale)
 for name,value in (('nan',np.nan),('inf',np.inf),('negative',-1.),('zero_pivot',0.)):
  m=np.eye(54,dtype=np.float32);m[17,17]=value;add(name,m)
 m=np.eye(54,dtype=np.float32);m[1,0]=.1;add('asymmetric',m)
 m=np.eye(54,dtype=np.float32);m[0,1]=m[1,0]=1.;add('singular_duplicate',m)
 rng=np.random.default_rng(8021)
 for k in range(16):
  q,_=np.linalg.qr(rng.normal(size=(54,54)));m=(q*np.geomspace(1.,10.**(1+k/4),54))@q.T;add('dense_spd_'+str(k),m)
 fixtures=[np.stack([m for _,m in cases[i:i+16]]) for i in range(0,len(cases),16)]
 fixtures.append(np.tile(np.eye(54,dtype=np.float32),(16,1,1)))
 for i,m in enumerate(fixtures):
  p=folder/f'input-{i}.npz';np.savez_compressed(p,mass=m);sources[str(p)]=digest(p)
 device=baseline=None;trace=None;report=dict(passed=False,sources_sha256=sources,records=[],trace_allocation_tracking=True,physics_cpu_fallback=False)
 with device_lock_path().open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   import torch,ttnn as tt
   from .generated_runtime import device_only
   from .decplm_world import Program
   from .mujoco_mass_factor_runtime_v3 import Factor
   torch.set_num_threads(1);sys.path.insert(0,str(root/'pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=256*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   batches=[tt.from_torch(torch.from_numpy(m.copy()),dtype=tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=device) for m in fixtures];slot=tt.clone(batches[0]);candidate=Factor(device);out=tt.empty((16,54,54),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device);baseline=Program(graph,utils)
   def run():tt.copy(candidate(slot),out)
   with device_only(utils):baseline.prepare_trace([batches[0]],device);run()
   tt.to_torch(out);tt.to_torch(baseline.output_slots[0])
   with device_only(utils):
    baseline.capture();trace=tt.begin_trace_capture(device,cq_id=0);run();tt.end_trace_capture(device,trace,cq_id=0)
   samples={'baseline':[],'candidate':[]}
   for i,batch in enumerate(batches):
    for repeat in range(3):
     for which in ([0,1] if repeat%2==0 else [1,0]):
      with device_only(utils):
       tt.synchronize_device(device);start=time.perf_counter()
       if which:tt.copy(batch,slot);tt.execute_trace(device,trace,cq_id=0,blocking=True)
       else:baseline([batch])
       tt.synchronize_device(device);samples['candidate' if which else 'baseline'].append(time.perf_counter()-start)
     a=tt.to_torch(out).numpy().copy();b=tt.to_torch(baseline.output_slots[0]).numpy().copy()
     if a.tobytes()!=b.tobytes():
      np.savez_compressed(folder/'mismatch.npz',actual=a,expected=b,mass=fixtures[i]);raise AssertionError((i,repeat,float(abs(a-b).max()),int(np.count_nonzero(a.view('uint32')!=b.view('uint32')))))
    report['records'].append(dict(fixture=i,bit_exact=True));print('MASS_FACTOR_PASS',i,flush=True)
   report.update(passed=True,environments=len(fixtures)*16,repeats=3,samples=samples,mean_seconds={k:float(np.mean(v)) for k,v in samples.items()},scope='Full factor edge and recovery parity against original NPU graph, including signed/zero/nonfinite diagonals, nonsymmetry and dense SPD. Not world throughput proof.')
  except BaseException as e:report['error']=repr(e);raise
  finally:
   if device is not None:
    if trace is not None:tt.release_trace(device,trace)
    if baseline is not None and baseline.trace is not None:tt.release_trace(device,baseline.trace)
    tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})
if __name__=='__main__':main()
