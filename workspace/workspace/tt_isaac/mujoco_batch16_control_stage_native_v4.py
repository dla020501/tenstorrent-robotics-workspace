"""Reproduce controlled input snapshots and expose device stages for diagnosis only."""
import fcntl,os,sys
from pathlib import Path
import numpy as np
from .storage import DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def main():
    os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';root=DATA/'decplm/mujoco-adaptive';folder=root/'batch16-control-stage-v4';folder.mkdir(parents=True,exist_ok=True);reference=root/'batch16-control-stage-v3';path=folder/'native.json';r=read_json(reference/'reference.json')
    if path.exists():raise FileExistsError('Preserve device stage diagnosis')
    assert r['passed'] and closed(r['sources_sha256']);sources={**r['sources_sha256'],str(reference/'reference.json'):digest(reference/'reference.json'),str(Path(__file__)):digest(__file__)};fixtures=[]
    for row in r['records']:
        with np.load(reference/row['file']) as z:fixtures.append({k:z[k].copy() for k in z.files})
    report=dict(passed=False,state='running',sources_sha256=sources,records=[],trajectory_accuracy_verified=False,physics_cpu_fallback=False);device=world=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import torch,ttnn as tt
            from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
            from .generated_runtime import device_only
            from .mujoco_batch16_world_fp64_newton import BatchWorld
            assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=1024*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
            def upload(x):return tt.from_torch(torch.from_numpy(x.copy()),dtype=tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=device)
            inputs=[[upload(v[k]) for k in ('ctrl','qfrc_applied','xfrc_applied')] for v in fixtures]
            with np.load(root/'batch-dynamics-v1/parameters.npz') as z:parameters={k:z[k].copy() for k in z.files}
            world=BatchWorld(device,utils,fixtures[0]['initial'],parameters)
            with device_only(utils,allow_control_vector=2960,allow_control_scalars=True):world.prepare(inputs[0])
            for row,fixture,values in zip(r['records'],fixtures,inputs,strict=True):
                world.integrator.reset(fixture['initial'])
                with device_only(utils,allow_control_vector=2960,allow_control_scalars=True):world(values)
                state=tt.to_torch(world.integrator.state).numpy().copy().view('float64');assert state.tobytes()==fixture['recorded_native_next'].tobytes(),row['step']
                arrays={'field_'+k:tt.to_torch(v).numpy().copy() for k,v in world.fields.items()};arrays.update({'solved_'+str(i):tt.to_torch(v).numpy().copy() for i,v in enumerate(world.solved)})
                assert not any(world.mask)
                arrays.update({key:tt.to_torch(value).numpy().copy() for key,value in zip(('efc_J','efc_D','efc_aref'),world.solver.compact.constraints.output_slots,strict=True)})
                arrays.update(friction=tt.to_torch(world.solver.compact.material.friction).numpy().copy(),compact_force=tt.to_torch(world.solver.compact.search.output_slots[1]).numpy().copy(),mapping=tt.to_torch(world.solver.compact.contacts.mapping).numpy().copy())
                arrays.update({'selected_'+str(i):tt.to_torch(v).numpy().copy() for i,v in enumerate(world.solver.compact.contacts.outputs)})
                arrays['selected_count']=tt.to_torch(world.solver.compact.contacts.count).numpy().copy()
                arrays.update(state=state,implicit_raw=tt.to_torch(world.implicit.function.raw).numpy().copy().view('float64'),iterations=world.iterations,full_mask=np.asarray(world.mask),groups=np.asarray(world.flags).reshape(16,185))
                p=folder/f"native-{row['step']}.npz";np.savez_compressed(p,**arrays);sources[str(p)]=digest(p);report['records'].append(dict(step=row['step'],file=p.name,sha256=digest(p),reproduces_trajectory_bits=True));write_json(path,report);print('CONTROL_STAGE_NATIVE',row['step'],flush=True)
            report.update(passed=True,state='checked',environments=len(fixtures)*16,trace_allocation_tracking=True,scope='Device stage diagnostics reproducing recorded one-step outputs; no trajectory accuracy credit')
        except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                if world is not None:
                    for p in world.traced_programs:
                        if p.trace is not None:tt.release_trace(device,p.trace)
                tt.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})

if __name__=='__main__':main()
