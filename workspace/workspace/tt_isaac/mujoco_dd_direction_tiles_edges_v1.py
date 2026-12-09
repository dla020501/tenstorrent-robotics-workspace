"""Check tiled conversion itself over zeros, ties, small and wide finite values."""
import os,sys,fcntl
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now,device_lock_path
from .mujoco_g29_status import closed
from .decplm_parameter_world import digest

def main():
 root=DATA/'decplm/mujoco-adaptive';folder=root/'dd-direction-tiles-edges-v1';folder.mkdir(exist_ok=True);path=folder/'native.json'
 if path.exists():raise FileExistsError(path)
 p=root/'shared-dot-search-v1/native.json';proof=read_json(p);assert proof['passed'] and closed(proof['sources_sha256']);sources={**proof['sources_sha256'],str(p):digest(p),str(Path(__file__)):digest(__file__)}
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';report=dict(passed=False,state='running',sources_sha256=sources,records=[]);device=None
 with device_lock_path().open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   import torch,ttnn as tt
   from .generated_runtime import device_only
   from .mujoco_dd_direction_tiles_runtime_v1 import Convert
   torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=128*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   rng=np.random.default_rng(8151);cases={}
   cases['zeros']=np.resize(np.array([0.,-0.]),(16,64))
   cases['ties']=np.resize(np.array([1.,1.+2**-24,1.+3*2**-24,-1.-2**-24]),(16,64))
   cases['small']=np.resize(np.array([2.**-149,2.**-150,2.**-126,-2.**-149,-2.**-150]),(16,64))
   cases['wide']=rng.normal(size=(16,64))*np.exp2(rng.integers(-100,100,size=(16,64)))
   raw=tt.from_torch(torch.zeros((16,128),dtype=torch.uint32),dtype=tt.uint32,layout=tt.ROW_MAJOR_LAYOUT,device=device);converter=Convert(device,raw)
   for name,value in cases.items():
    src=tt.from_torch(torch.from_numpy(value.copy().view(np.uint32)),dtype=tt.uint32,layout=tt.ROW_MAJOR_LAYOUT,device=device)
    with device_only(utils):tt.copy(src,raw);converter()
    expected=np.zeros((32,64),np.float64);expected[:16,:54]=value[:,:54];hi=expected.astype(np.float32);lo=(expected-hi.astype(np.float64)).astype(np.float32)
    for index,(output,wanted) in enumerate(zip(converter.outputs,(hi,lo))):
     actual=tt.to_torch(output).numpy().copy();assert actual.tobytes()==wanted.tobytes(),(name,index)
    report['records'].append(dict(name=name,all_values_and_padding_bit_exact=True))
   report.update(passed=True,state='checked',environments=64,physics_cpu_fallback=False,scope='Direct conversion test against host FP32 split on finite values including subnormal/ties. No full physics accuracy claim.')
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})
if __name__=='__main__':main()
