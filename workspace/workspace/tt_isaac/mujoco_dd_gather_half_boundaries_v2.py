"""Full candidate-output parity for changing inputs and contact-region boundaries."""
import os,sys,fcntl
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .mujoco_g29_status import closed
from .decplm_parameter_world import digest

def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';root=DATA/'decplm/mujoco-adaptive';folder=root/'dd-gather-half-boundaries-v2';folder.mkdir(exist_ok=True);path=folder/'native.json'
 if path.exists():raise FileExistsError(path)
 p=root/'dd-search-half-v3/native.json';proof=read_json(p);assert proof['passed'] and closed(proof['sources_sha256']);sources={**proof['sources_sha256'],str(p):digest(p),str(Path(__file__)):digest(__file__)}
 report=dict(passed=False,state='running',sources_sha256=sources,records=[],physics_cpu_fallback=False,trace_allocation_tracking=True);device=None;traces=[]
 with device_lock_path().open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   import torch,ttnn as tt
   from .generated_runtime import device_only
   from .mujoco_dd_gather_change_runtime import Probe as Baseline
   from .mujoco_dd_gather_change_half_runtime_v2 import Probe as Candidate
   torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=128*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   def upload(x):return tt.from_torch(torch.from_numpy(x.copy()),dtype=tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=device)
   rng=np.random.default_rng(74271);fixtures=[]
   for kind in ('zero','boundary','cancellation','scale','zero'):
    a=[np.zeros((16,256),np.float32) for _ in range(6)]+[np.zeros((16,1024),np.float32)]
    a[5][:]=1.;friction=a[6].reshape(16,64,16);friction[:,:,:2]=1.
    if kind=='boundary':
     values=np.resize(np.array([-2.,-1.,-1e-7,0.,1e-7,1.,2.],np.float32),(16,192));a[0][:,36:228]=values;a[2][:,36:228]=-values
     friction[:,:,0]=np.resize(np.array([0.,1e-6,1.,2.],np.float32),(16,64))
    if kind in ('cancellation','scale'):
     a[0][:]=rng.normal(size=(16,256)).astype(np.float32);a[2][:]=rng.normal(size=(16,256)).astype(np.float32)
     a[1][:]=rng.normal(size=(16,256)).astype(np.float32)*2**-25;a[3][:]=rng.normal(size=(16,256)).astype(np.float32)*2**-25
     a[4][:]=a[0] if kind=='cancellation' else 0.
     if kind=='scale':
      for i in range(4):a[i]*=np.exp2(np.arange(16,dtype=np.float32)[:,None]-8)
    fixtures.append((kind,a))
   inputs=[upload(x) for x in fixtures[0][1]];uploads=[[upload(x) for x in a] for _,a in fixtures]
   impratio=read_json(root/'newton-fp64-search-v1/reference.json')['metadata'][0];probes=[Baseline(device,inputs,impratio),Candidate(device,inputs,impratio)]
   with device_only(utils):
    for src,dst in zip(uploads[0],inputs):tt.copy(src,dst)
    for probe in probes:probe(0)
   for probe in probes:
    for output in probe.outputs:tt.to_torch(output)
   with device_only(utils):
    for probe in probes:
     tt.synchronize_device(device);trace=tt.begin_trace_capture(device,cq_id=0);probe(0);tt.end_trace_capture(device,trace,cq_id=0);traces.append(trace)
   for index,((kind,arrays),values) in enumerate(zip(fixtures,uploads)):
    with device_only(utils):
     for src,dst in zip(values,inputs):tt.copy(src,dst)
     for trace in traces:tt.execute_trace(device,trace,cq_id=0,blocking=True)
    for left,right in zip(probes[0].outputs,probes[1].outputs):
     x=tt.to_torch(left).numpy().copy();y=tt.to_torch(right).numpy().copy();assert x.tobytes()==y.tobytes(),(index,kind);assert np.isfinite(x).all(),(index,kind,'nonfinite baseline')
    report['records'].append(dict(case=index,kind=kind,all_candidate_hi_lo_bit_exact=True))
   report.update(passed=True,state='checked',environments=80,candidates_per_environment=52,contacts_per_environment=64,scope='Synthetic finite region/cancellation/scale inputs plus zero recovery, exact parity with original gather. Component equivalence only, not independent MuJoCo or whole-world speedup.')
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:
    for trace in traces:tt.release_trace(device,trace)
    tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})
if __name__=='__main__':main()
