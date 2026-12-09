"""Whole velocity stage exact parity and paired trace timings on validated poses."""
import fcntl,os,sys,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';root=DATA/'decplm';folder=root/'mujoco-adaptive/velocity-body-force-edges-v1';folder.mkdir(exist_ok=True);path=folder/'native.json'
 if path.exists():raise FileExistsError(path)
 sources={};proofs={}
 for name in ('batch16-dynamics-v2','static-gather-v4'):
  p=root/'mujoco-adaptive'/name/'native.json';v=read_json(p);assert v['passed'] and closed(v['sources_sha256']);sources.update(v['sources_sha256']);sources[str(p)]=digest(p);proofs[name]=v
 for p in (Path(__file__),*[ROOT/'tt_isaac'/name for name in ('mujoco_velocity_gather_transform_v1.py','mujoco_velocity_body_force_runtime_v1.py','mujoco_velocity_body_force_transform_v1.py','kernels/mujoco_velocity_body_force_reader_v1.cpp','kernels/mujoco_velocity_body_force_compute_v1.cpp','kernels/mujoco_velocity_body_force_writer_v1.cpp')]):sources[str(p)]=digest(p)
 for p in (ROOT/'tt_isaac/mujoco_static_gather_runtime_v5.py',root/'mujoco-adaptive/velocity-gather-map-v1/reference.json'):sources[str(p)]=digest(p)
 p=root/'parameterized-core/batch16-opt-v2/contract.json';sources[str(p)]=digest(p);stage=next(s for s in read_json(p)['stages'] if s['name']=='fwd_velocity');names=read_json(root/'runtime/schema.json')['names'];inverse={v:k for k,v in names.items()}
 p=root/'mujoco-adaptive/batch-dynamics-v1/parameters.npz';sources[str(p)]=digest(p)
 with np.load(p) as z:parameters={k:np.stack([z[k]]*16) for k in z.files}
 fixtures=[]
 for row in proofs['batch16-dynamics-v2']['records']:
  p=root/'mujoco-adaptive/batch16-dynamics-v2'/row['file'];assert digest(p)==row['sha256'];sources[str(p)]=digest(p)
  with np.load(p) as z:fixtures.append(([parameters[i['parameter']] if 'parameter' in i else z[inverse[i['data_leaf']]].copy() for i in stage['inputs']],[z[inverse[k]].copy() for k in stage['output_leaves']]))
 rng=np.random.default_rng(3219)
 for case in range(5):
  xs=[x.copy() for x in fixtures[0][0]]
  for k in (0,1,2):
   if case==0:xs[k]=rng.uniform(-2,2,xs[k].shape).astype(np.float32)
   elif case==1:xs[k]=np.resize(np.array([0.,-0.],np.float32),xs[k].shape)
   elif case==2:xs[k]=np.resize(np.array([0.,-0.,1e-40,-1e-40,1e-37,-1e-37],np.float32),xs[k].shape)
   elif case==3:xs[k].flat[::73]=np.resize(np.array([np.nan,np.inf,-np.inf],np.float32),xs[k].flat[::73].shape)
   else:xs[k]=rng.uniform(-1,1,xs[k].shape).astype(np.float32)*np.float32([1e-6,1e3,1e12][k])
  fixtures.append((xs,[]))
 fixtures.append(([x.copy() for x in fixtures[0][0]],[]))
 report=dict(passed=False,state='running',sources_sha256=sources,records=[],physics_cpu_fallback=False,trace_allocation_tracking=True);device=None;programs=[]
 with device_lock_path().open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   import torch,ttnn as tt
   from .decplm_world import Program
   from .generated_runtime import device_only
   from .mujoco_velocity_gather_transform_v1 import install as baseline_install
   from .mujoco_velocity_body_force_transform_v1 import install
   torch.set_num_threads(1);sys.path.insert(0,str(root/'pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=1024*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   batches=[[tt.from_torch(torch.from_numpy(x.copy()),dtype=tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=device) for x in values] for values,_ in fixtures]
   programs=[Program(root/'parameterized-core/batch16-opt-v2/fwd_velocity/codegen/graph_0',utils) for _ in range(2)];baseline_install(programs[0]);report['transform']=install(programs[1])
   with device_only(utils):
    for program in programs:program.prepare_trace(batches[0],device)
   for program in programs:
    for value in program.output_slots:tt.to_torch(value)
   with device_only(utils):
    for program in programs:program.capture()
   samples={'baseline':[],'candidate':[]}
   for index,(batch,(_,expected)) in enumerate(zip(batches,fixtures)):
    for repeat in range(4):
     order=list(enumerate(programs))
     if repeat%2:order.reverse()
     for which,program in order:
      with device_only(utils):
       tt.synchronize_device(device);start=time.perf_counter();outputs=program(batch);tt.synchronize_device(device);samples['candidate' if which else 'baseline'].append(time.perf_counter()-start)
      actual=[tt.to_torch(value).numpy().copy() for value in outputs]
      if which==0:baseline_arrays=actual
      else:
       assert len(actual)==len(baseline_arrays)==6
       for field,(value,ref) in enumerate(zip(actual,baseline_arrays)):assert value.tobytes()==ref.tobytes(),(index,repeat,which,field)
      if repeat==0:
       dest=folder/f'batch-{index}-{which}.npz';np.savez_compressed(dest,**{str(i):v for i,v in enumerate(actual)});sources[str(dest)]=digest(dest)
    report['records'].append(dict(fixture=index,all_outputs_bit_exact=True));print('velocity_STAGE_PASS',index,flush=True)
   report.update(passed=True,state='checked',environments=16*len(fixtures),repeats=4,samples=samples,mean_seconds={k:float(np.mean(v)) for k,v in samples.items()},scope='Full velocity stage traced paired parity against validated dynamics fixtures; includes inputcopies/dispatch, not complete world throughput.')
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:
    for program in programs:
     if program.trace is not None:tt.release_trace(device,program.trace)
    tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})
if __name__=='__main__':main()
