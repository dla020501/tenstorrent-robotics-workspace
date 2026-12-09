"""Material gather and force scatter boundaries, with distinct environment payloads."""
import fcntl,os
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,write_json,now,device_lock_path
from .decplm_parameter_world import digest


def native():
    folder=DATA/'decplm/mujoco-adaptive/batch-material-v1';folder.mkdir(parents=True,exist_ok=True);path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve batched material boundary attempt')
    paths=[Path(__file__),*[ROOT/'tt_isaac'/n for n in ('mujoco_batch_material_runtime_v2.py','mujoco_batch_contacts_runtime.py','kernels/mujoco_batch_material_reader_v2.cpp','kernels/mujoco_batch_force_expand_reader_v2.cpp')]]
    report=dict(state='initializing',passed=False,pid=os.getpid(),cases=[],sources_sha256={str(p):digest(p) for p in paths},complete_batched_physics_verified=False,cpu_speedup_verified=False);device=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);write_json(path,report)
        try:
            import torch,ttnn
            from types import SimpleNamespace
            from .generated_runtime import device_only
            from .mujoco_batch_material_runtime_v2 import DeviceBatchMaterial
            torch.set_num_threads(1);device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),l1_small_size=32768);grid=device.compute_with_storage_grid_size()
            utils=SimpleNamespace(execute_cpu_hoisted_function=lambda xs,f:f(*xs))
            def upload(x):return ttnn.from_torch(torch.from_numpy(x.copy()),dtype=ttnn.int32 if x.dtype==np.int32 else ttnn.uint32 if x.dtype==np.uint32 else ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            friction=(1+np.arange(12495*5,dtype=np.float32).reshape(12495,5)/65536).astype(np.float32)
            np.savez_compressed(folder/'metadata.npz',friction=friction)
            for b in (4,16):
                normal_map=np.zeros((b,64),np.int32);normal_status=np.zeros((b,8),np.uint32)
                for env in range(b):
                    count=(0,1,64,17)[env%4];normal_status[env,1]=count;normal_map[env,:count]=np.linspace(env,12494-env,count,dtype=np.int32)
                normal_force=np.arange(b*228,dtype=np.float32).reshape(b,228)*.125-3.
                contacts=SimpleNamespace(batch_size=b,core_coords=[ttnn.CoreCoord(i%grid.x,i//grid.x) for i in range(b)],mapping=upload(normal_map),status=upload(normal_status))
                material=DeviceBatchMaterial(device,utils,contacts,friction)
                for name in ('normal','overflow','negative-index','too-large-index','duplicate-index','upstream-failure','nonfinite-force','inactive-nan','recovery'):
                    mapping=normal_map.copy();flags=normal_status.copy();force=normal_force.copy();bad_gather=False;bad_expand=False
                    if name=='overflow':flags[1,1]=65;bad_gather=bad_expand=True
                    elif name=='negative-index':mapping[1,0]=-1;bad_gather=bad_expand=True
                    elif name=='too-large-index':mapping[1,0]=12495;bad_gather=bad_expand=True
                    elif name=='duplicate-index':flags[1,1]=2;mapping[1,:2]=7;bad_gather=bad_expand=True
                    elif name=='upstream-failure':flags[1,0]=1;bad_gather=bad_expand=True
                    elif name=='nonfinite-force':force[1,0]=np.nan;bad_expand=True
                    elif name=='inactive-nan':force[1,-1]=np.nan
                    ttnn.copy(upload(mapping),contacts.mapping);ttnn.copy(upload(flags),contacts.status);f=upload(force)
                    with device_only(utils):selected=material.gather()
                    selected=ttnn.to_torch(selected).numpy().copy();gstatus=ttnn.to_torch(material.status).numpy().copy()
                    with device_only(utils):expanded=material.expand(f)
                    expanded=ttnn.to_torch(expanded).numpy().copy();status=ttnn.to_torch(material.status).numpy().copy()
                    np.savez_compressed(folder/f'{b}-{name}.npz',mapping=mapping,flags=flags,force=force,selected=selected,gather_status=gstatus,expanded=expanded,status=status)
                    for env in range(b):
                        count=int(flags[env,1]);bg=env==1 and bad_gather;be=env==1 and bad_expand
                        np.testing.assert_array_equal(gstatus[env],[int(bg),count,0,0,0,0,0,0]);np.testing.assert_array_equal(status[env],[int(be),count,0,0,0,0,0,0])
                        if bg:assert np.isnan(selected[env]).all()
                        else:
                            expected=np.ones((64,5),np.float32);expected[:count]=friction[mapping[env,:count]];np.testing.assert_array_equal(selected[env],expected)
                        if be:assert np.isnan(expanded[env]).all()
                        else:
                            expected=np.zeros(37521,np.float32);expected[:36]=force[env,:36]
                            rows=36+(3*mapping[env,:count,None]+np.arange(3)).ravel();expected[rows]=force[env,36:36+3*count];np.testing.assert_array_equal(expanded[env],expected)
                    report['cases'].append(dict(batch_size=b,name=name,passed=True));report['state']='running';write_json(path,report)
                print('BATCH_MATERIAL_NATIVE',b,9,flush=True)
            report.update(state='checked',passed=True,outputs_sha256={p.name:digest(p) for p in folder.glob('*.npz')})
        except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})


if __name__=='__main__':native()
