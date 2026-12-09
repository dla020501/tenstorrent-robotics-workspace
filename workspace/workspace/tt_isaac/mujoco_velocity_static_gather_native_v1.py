"""Direct-gather parity against unchanged SFPU masked reductions."""
import os,sys,fcntl
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .mujoco_g29_status import closed
from .decplm_parameter_world import digest

def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';root=DATA/'decplm/mujoco-adaptive';folder=root/'velocity-static-gather-v1';folder.mkdir(exist_ok=True);path=folder/'native.json'
 if path.exists():raise FileExistsError(path)
 p=root/'velocity-gather-map-v1/reference.json';ref=read_json(p);assert ref['passed'] and closed(ref['sources_sha256']);sources={**ref['sources_sha256'],str(p):digest(p)}
 for p in (Path(__file__),ROOT/'tt_isaac/mujoco_static_gather_runtime_v5.py',ROOT/'tt_isaac/kernels/mujoco_static_gather_reader_v3.cpp'):sources[str(p)]=digest(p)
 report=dict(passed=False,state='running',sources_sha256=sources,records=[]);device=None
 with device_lock_path().open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   import torch,ttnn as tt
   from .generated_runtime import device_only
   from .mujoco_static_gather_runtime_v5 import gather
   from .mujoco_exact_sfpu_reduce_runtime_v2 import exact_reduce
   torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=128*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   rng=np.random.default_rng(9164)
   def upload(x,layout):return tt.from_torch(torch.from_numpy(x.copy()),dtype=tt.float32,layout=layout,device=device)
   for row in ref['records']:
    width=row['width'];indices=row['indices'];mask=np.arange(54)[None,:]==np.array(indices)[:,None]
    for kind in ('normal','signed_zero','subnormal'):
     x=rng.normal(size=(1,54,width)).astype(np.float32)
     if kind=='signed_zero':x=np.resize(np.array([0.,-0.],np.float32),x.shape)
     if kind=='subnormal':x=np.resize(np.array([2.**-149,-2.**-149,2.**-126,-2.**-126],np.float32),x.shape)
     dense=np.where(mask[:,:,None],x,0.).transpose(0,2,1).reshape(-1,54);dense=np.pad(dense,((0,0),(0,10)))
     source=upload(x.reshape(row['source_shape']),tt.TILE_LAYOUT);matrix=upload(dense,tt.TILE_LAYOUT)
     with device_only(utils):expected=exact_reduce(matrix);actual=gather(source,indices)
     left=tt.to_torch(expected).numpy().copy();right=tt.to_torch(actual).numpy().copy()
     if left.tobytes()!=right.tobytes():
      np.savez_compressed(folder/'mismatch.npz',expected=left,actual=right,source=x,indices=indices)
      raise AssertionError((row['target'],kind,float(abs(left-right).max())))
     report['records'].append(dict(target=row['target'],kind=kind,bit_exact=True))
   report.update(passed=True,state='checked',scope='37 statically proven gather patterns compared to original masked SFPU reduction; finite normal/zero/subnormal fixtures. No full stage or world validation yet.')
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})
if __name__=='__main__':main()
