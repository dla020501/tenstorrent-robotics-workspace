"""Paired traced full constraint graphs with direct root COM lookup."""
import os,sys,fcntl,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';root=DATA/'decplm/mujoco-adaptive';folder=root/'constraint-jacobian-edges-v2';folder.mkdir(exist_ok=True);path=folder/'native.json'
 if path.exists():raise FileExistsError(path)
 p=root/'batch16-weight-lookup-v1/audit.json';proof=read_json(p);assert proof['passed'] and closed(proof['sources_sha256']);hashes={**proof['sources_sha256'],str(p):digest(p)}
 for name in ('mujoco_constraint_jacobian_edges_v2.py','mujoco_constraint_jacobian_runtime_v2.py','mujoco_constraint_jacobian_transform_v2.py','kernels/mujoco_constraint_jacobian_reader_v2.cpp','kernels/mujoco_constraint_jacobian_compute_v2.cpp','mujoco_constraint_jacobian_edges_v1.py','mujoco_constraint_jacobian_native_v1.py','mujoco_constraint_jacobian_runtime_v1.py','mujoco_constraint_jacobian_transform_v1.py','kernels/mujoco_constraint_jacobian_reader_v1.cpp','kernels/mujoco_constraint_jacobian_compute_v1.cpp','kernels/mujoco_constraint_jacobian_writer_v1.cpp','mujoco_constraint_weight_lookup_native_v1.py','mujoco_constraint_weight_lookup_runtime_v1.py','mujoco_constraint_weight_lookup_transform_v1.py','kernels/mujoco_constraint_weight_lookup_reader_v1.cpp','mujoco_constraint_body_lookup_native_v2.py','mujoco_constraint_body_lookup_runtime_v1.py','mujoco_constraint_body_lookup_transform_v1.py','mujoco_com_pos_gather_transform_v2.py','kernels/mujoco_constraint_body_lookup_reader_v1.cpp','mujoco_constraint_ancestry_runtime_v1.py','kernels/mujoco_constraint_ancestry_reader_v1.cpp','mujoco_constraint_ancestry_native_v2.py','mujoco_constraint_root_com_runtime_v1.py','mujoco_constraint_ancestry_transform_v1.py','kernels/mujoco_constraint_root_com_reader_v1.cpp'):
  p=ROOT/'tt_isaac'/name;hashes[str(p)]=digest(p)
 source=root/'batch16-constraints-v1';reference=read_json(source/'reference.json');assert reference['passed'];fixtures=[]
 for row in reference['batches']:
  p=source/f"batch-{row['start']}-inputs.npz";hashes[str(p)]=digest(p)
  with np.load(p) as z:fixtures.append([z[str(i)].copy() for i in range(14)])
 # Exercise every fixed-model geometry on both sides, independent of recorded contacts.
 rows=list(reference['batches'])
 for index in range(2):
  batch=[x.copy() for x in fixtures[index]]
  ids=np.arange(16*64*2,dtype=np.int32).reshape(16,64,2)
  batch[12]=((ids+index)%118).astype(np.int32)
  batch[4].fill(-0.001)
  batch[13].fill(64)
  fixtures.append(batch);rows.append({'start':1000+index})
 batch=[x.copy() for x in fixtures[0]];batch[12]=np.resize(np.array([-236,-119,-118,-117,-1,0,1,116,117,118,236],np.int32),(16,64,2));batch[4].fill(-.001);batch[13].fill(64);fixtures.append(batch);rows.append({'start':2000})
 rng=np.random.default_rng(8021)
 for case in range(4):
  batch=[x.copy() for x in fixtures[3]]
  for index in (2,3,5,6):
   if case==0:batch[index]=rng.uniform(-2,2,batch[index].shape).astype(np.float32)
   elif case==1:batch[index]=np.resize(np.array([0.,-0.],np.float32),batch[index].shape)
   elif case==2:batch[index]=np.resize(np.array([0.,-0.,1e-40,-1e-40,1e-37,-1e-37],np.float32),batch[index].shape)
   else:batch[index].flat[::97]=np.resize(np.array([np.nan,np.inf,-np.inf],np.float32),batch[index].flat[::97].shape)
  fixtures.append(batch);rows.append({'start':3000+case})
 fixtures.append([x.copy() for x in fixtures[0]]);rows.append({'start':4000})
 reference['batches']=rows
 report=dict(passed=False,state='running',sources_sha256=hashes,records=[],trace_allocation_tracking=True,physics_cpu_fallback=False,scope='Original batch16 constraint graphs on recorded inputs. Bitwise comparison of all three outputs and alternating-order stage timing; not world or CPU speedup proof.');device=None;programs=[];samples={'baseline':[],'candidate':[]}
 with device_lock_path().open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   import torch,ttnn as tt
   from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
   from .generated_runtime import device_only
   from .decplm_world import Program
   from .mujoco_constraint_jacobian_transform_v1 import install as baseline_install
   from .mujoco_constraint_jacobian_transform_v2 import install
   assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=512*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   def upload(x):return tt.from_torch(torch.from_numpy(x.copy()),dtype=tt.int32 if x.dtype==np.int32 else tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=device)
   batches=[[upload(x) for x in batch] for batch in fixtures];graph=root/'batch16-solver-opt-v1/constraints/codegen/graph_0';programs=[Program(graph,utils),Program(graph,utils)];baseline_install(programs[0]);report['transform']=install(programs[1])
   with device_only(utils):
    for program in programs:program.prepare_trace(batches[0],device)
   for program in programs:
    for value in program.output_slots:tt.to_torch(value)
   with device_only(utils):
    for program in programs:program.capture()
   for row,batch in zip(reference['batches'],batches):
    with device_only(utils):
     for repeat in range(4):
      for index in ([0,1] if repeat%2==0 else [1,0]):
       start=time.perf_counter();programs[index](batch);tt.synchronize_device(device);samples[['baseline','candidate'][index]].append(time.perf_counter()-start)
    arrays=[[tt.to_torch(x).numpy().copy() for x in program.output_slots] for program in programs]
    equal=[x.tobytes()==y.tobytes() for x,y in zip(*arrays)];errors=[0.0 if exact else (float(np.max(abs(x-y))) if np.isfinite(x-y).all() else None) for x,y,exact in zip(*arrays,equal)]
    dest=folder/f"batch-{row['start']}.npz";np.savez_compressed(dest,**{f'{name}_{i}':v for name,values in zip(('baseline','candidate'),arrays) for i,v in enumerate(values)});hashes[str(dest)]=digest(dest)
    report['records'].append(dict(start=row['start'],bit_exact=equal,errors=errors));print('ROOT_COM_CONSTRAINT',report['records'][-1],flush=True);assert all(equal)
   report.update(passed=True,state='checked',environments=16*len(fixtures),all_118_geometry_ids_both_sides=True,phase_samples=samples,phase_mean_seconds={k:float(np.mean(v)) for k,v in samples.items()})
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:
    for program in programs:
     if program.trace is not None:tt.release_trace(device,program.trace)
    tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})
if __name__=='__main__':main()
