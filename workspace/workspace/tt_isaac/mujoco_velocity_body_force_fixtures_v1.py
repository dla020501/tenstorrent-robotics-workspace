"""Whole velocity stage exact parity and paired trace timings on validated poses."""
import fcntl,os,sys,time,ast,inspect,linecache
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';root=DATA/'decplm';folder=root/'mujoco-adaptive/velocity-body-force-fixtures-v1';folder.mkdir(exist_ok=True);path=folder/'native.json'
 if path.exists():raise FileExistsError(path)
 sources={};proofs={}
 for name in ('batch16-dynamics-v2','static-gather-v4'):
  p=root/'mujoco-adaptive'/name/'native.json';v=read_json(p);assert v['passed'] and closed(v['sources_sha256']);sources.update(v['sources_sha256']);sources[str(p)]=digest(p);proofs[name]=v
 for p in (Path(__file__),ROOT/'tt_isaac/mujoco_velocity_gather_transform_v1.py'):sources[str(p)]=digest(p)
 for p in (ROOT/'tt_isaac/mujoco_static_gather_runtime_v5.py',root/'mujoco-adaptive/velocity-gather-map-v1/reference.json'):sources[str(p)]=digest(p)
 p=root/'parameterized-core/batch16-opt-v2/contract.json';sources[str(p)]=digest(p);stage=next(s for s in read_json(p)['stages'] if s['name']=='fwd_velocity');names=read_json(root/'runtime/schema.json')['names'];inverse={v:k for k,v in names.items()}
 p=root/'mujoco-adaptive/batch-dynamics-v1/parameters.npz';sources[str(p)]=digest(p)
 with np.load(p) as z:parameters={k:np.stack([z[k]]*16) for k in z.files}
 fixtures=[]
 for row in proofs['batch16-dynamics-v2']['records']:
  p=root/'mujoco-adaptive/batch16-dynamics-v2'/row['file'];assert digest(p)==row['sha256'];sources[str(p)]=digest(p)
  with np.load(p) as z:fixtures.append(([parameters[i['parameter']] if 'parameter' in i else z[inverse[i['data_leaf']]].copy() for i in stage['inputs']],[z[inverse[k]].copy() for k in stage['output_leaves']]))
 report=dict(passed=False,state='running',sources_sha256=sources,records=[],physics_cpu_fallback=False,trace_allocation_tracking=True);device=None;programs=[]
 with device_lock_path().open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   import torch,ttnn as tt
   from .decplm_world import Program
   from .generated_runtime import device_only
   from .mujoco_velocity_gather_transform_v1 import install
   torch.set_num_threads(1);sys.path.insert(0,str(root/'pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=1024*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   batches=[[tt.from_torch(torch.from_numpy(x.copy()),dtype=tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=device) for x in values] for values,_ in fixtures]
   programs=[Program(root/'parameterized-core/batch16-opt-v2/fwd_velocity/codegen/graph_0',utils)];program=programs[0];install(program)
   from .mujoco_velocity_gather_transform_v1 import transform
   from .generated_runtime import freeze_static_slice_indices
   tree=ast.parse(inspect.getsource(program.module._main));fn=tree.body[0];assert isinstance(fn.body[-1],ast.Return)
   fn.body[-1].value.elts.extend(ast.Name(id=n,ctx=ast.Load()) for n in ('activation_2','ttnn_reshape_100','ttnn_reshape_174','ttnn_add_297'))
   tree,counts=transform(ast.unparse(tree),[]);source=ast.unparse(tree)+'\n';filename=program.module.__file__+'::body_force_fixture_v1';linecache.cache[filename]=(len(source),None,source.splitlines(keepends=True),filename)
   exec(compile(source,filename,'exec'),program.module.__dict__);program.module.static_slices_frozen=False;freeze_static_slice_indices(program.module,tt)
   for index,(batch,(_,expected)) in enumerate(zip(batches,fixtures)):
    with device_only(utils):outputs=program.module._main(batch)
    arrays=[tt.to_torch(x).numpy().copy() for x in outputs]
    assert len(arrays)==10
    for field,(value,ref) in enumerate(zip(arrays[:6],expected)):assert value.tobytes()==ref.tobytes(),(index,field)
    dest=folder/f'batch-{index}.npz';np.savez_compressed(dest,**dict(zip(('inertia','velocity','acceleration','force'),arrays[6:])));sources[str(dest)]=digest(dest)
    report['records'].append(dict(fixture=index,file=dest.name,sha256=digest(dest),shapes=[list(x.shape) for x in arrays[6:]],all_six_original_outputs_bit_exact=True));print('BODY_FORCE_FIXTURE',index,flush=True)
    del outputs
   report.update(passed=True,state='checked',environments=80,trace_captured=False,scope='Offline NPU fixture export from original velocity graph with retained intermediate tensors; all six final outputs exact to validated fixtures. No fused body-force implementation or timing claim.')
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:
    for program in programs:
     if program.trace is not None:tt.release_trace(device,program.trace)
    tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})
if __name__=='__main__':main()
