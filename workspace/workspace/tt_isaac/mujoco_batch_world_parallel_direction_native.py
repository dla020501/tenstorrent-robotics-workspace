"""Persistent four-environment trajectories, including forced full-solver switches."""
import fcntl,os,sys
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_batch_world_native import directory
CASES=[0,4,8,12]


def forced(step):return [0,1,0,0] if step==8 else [1,1,1,1] if step==16 else [1,0,0,1] if step==32 else None


def native():
    os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1'
    folder=directory();path=folder/'parallel_direction.json';a=read_json(folder/'audit.json')
    if path.exists():raise FileExistsError('Preserve full batch continuous attempt')
    assert a['passed'] and closed(a['sources_sha256'])
    hashes={**a['sources_sha256'],str(folder/'audit.json'):digest(folder/'audit.json'),str(Path(__file__)):digest(__file__)}
    extra=folder.parent/'batch-extra-contacts-v1/audit.json';proof=read_json(extra);assert proof['passed'] and closed(proof['sources_sha256']);hashes.update(proof['sources_sha256'])
    for p in (extra,ROOT/'tt_isaac/mujoco_batch_collision_runtime_v3.py',ROOT/'tt_isaac/mujoco_batch_world_v2.py',ROOT/'tt_isaac/mujoco_batch_world_trace.py',ROOT/'tt_isaac/mujoco_batch_world_trace_v2.py',ROOT/'tt_isaac/mujoco_batch_newton_fused.py',ROOT/'tt_isaac/mujoco_batch_newton_parallel_direction.py',ROOT/'tt_isaac/mujoco_batch_world_parallel_direction.py'):hashes[str(p)]=digest(p)
    component=folder.parent/'batch-newton-parallel-direction-v1/audit.json';proof=read_json(component);assert proof['passed'] and closed(proof['sources_sha256']);hashes.update(proof['sources_sha256']);hashes[str(component)]=digest(component)
    force=folder.parent/'batch-force-only-v1/native.json';verified=read_json(force);assert verified['passed'] and verified['bit_exact_force'] and closed(verified['sources_sha256']);hashes.update(verified['sources_sha256']);hashes[str(force)]=digest(force)
    hashes[str(ROOT/'tt_isaac/mujoco_batch_world_sfpu_search.py')]=digest(ROOT/'tt_isaac/mujoco_batch_world_sfpu_search.py')
    hashes[str(ROOT/'tt_isaac/mujoco_batch_world_force_only.py')]=digest(ROOT/'tt_isaac/mujoco_batch_world_force_only.py')
    graph=folder.parent/'articulated-exact-v1/export.json';proof=read_json(graph)
    assert proof['passed'] and closed(proof['sources_sha256']) and closed(proof['outputs_sha256'])
    hashes.update(proof['sources_sha256']);hashes.update(proof['outputs_sha256']);hashes[str(graph)]=digest(graph)
    hashes[str(ROOT/'tt_isaac/mujoco_batch_world_exact_linear.py')]=digest(ROOT/'tt_isaac/mujoco_batch_world_exact_linear.py')
    packed=folder.parent/'collision-parallel-v3/native.json';proof=read_json(packed)
    assert proof['passed'] and closed(proof['sources_sha256'])
    hashes.update(proof['sources_sha256']);hashes[str(packed)]=digest(packed)
    hashes[str(ROOT/'tt_isaac/mujoco_batch_world_articulated_exact.py')]=digest(ROOT/'tt_isaac/mujoco_batch_world_articulated_exact.py')
    hashes[str(ROOT/'tt_isaac/mujoco_batch_world_collision_parallel.py')]=digest(ROOT/'tt_isaac/mujoco_batch_world_collision_parallel.py')
    source=folder.parent/'batch-dynamics-v1';fixtures=[]
    for i in CASES:
        with np.load(source/f'case-{i}.npz') as z:fixtures.append({k:z[k].copy() for k in z.files})
    initial=np.stack([np.r_[v['input_qpos'].astype('float64'),v['input_qvel'].astype('float64'),0.] for v in fixtures])
    report=dict(state='running',passed=False,pid=os.getpid(),sources_sha256=hashes,records=[],initial_cases=CASES,physics_cpu_fallback=False,cpu_speedup_verified=False,complete_batched_physics_verified=False);device=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import torch,ttnn
            from .generated_runtime import device_only
            from .mujoco_batch_world_parallel_direction import BatchWorld
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
            assert TRACE_ALLOC_TRACKING
            device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),l1_small_size=32768,trace_region_size=1024*1024*1024)
            utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=ttnn.FabricConfig.DISABLED
            inputs=[ttnn.from_torch(torch.from_numpy(np.stack([v['input_'+k] for v in fixtures])),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device) for k in ('ctrl','qfrc_applied','xfrc_applied')]
            with np.load(source/'parameters.npz') as z:parameters={k:z[k].copy() for k in z.files}
            world=BatchWorld(device,utils,initial,parameters)
            with device_only(utils,allow_control_vector=740,allow_control_scalars=True):world.prepare(inputs)
            for step in range(64):
                mask=forced(step)
                with device_only(utils,allow_control_vector=740,allow_control_scalars=True):world(inputs,mask)
                raw=ttnn.to_torch(world.integrator.state).numpy().copy().view('float64');assert np.isfinite(raw).all()
                file=f'parallel_direction-{step}.npz';np.savez_compressed(folder/file,state=raw,iterations=world.iterations,full_mask=np.asarray(world.mask),groups=np.asarray(world.flags).reshape(4,185));report['records'].append(dict(step=step,forced=mask,file=file,sha256=digest(folder/file)));write_json(path,report)
                if step%8==0:print('BATCH_WORLD_CONTINUOUS_NATIVE',step,flush=True)
            report.update(state='executed',passed=True,steps=64,environments=256,trace_allocation_tracking=True,trace_replays=[p.replays for p in world.traced_programs])
        except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                if 'world' in locals():
                    for p in world.traced_programs:
                        if p.trace is not None:ttnn.release_trace(device,p.trace)
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})


def audit():
    import mujoco
    assert mujoco.__version__=='3.3.2'
    folder=directory();path=folder/'parallel_direction-audit.json';n=read_json(folder/'parallel_direction.json');source=folder.parent/'batch-dynamics-v1'
    if path.exists():raise FileExistsError('Preserve continuous independent C audit')
    assert n['passed'] and n['state']=='executed' and closed(n['sources_sha256']) and n['initial_cases']==CASES and [r['step'] for r in n['records']]==list(range(64))
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));states=[]
    for i in CASES:
        d=mujoco.MjData(model)
        with np.load(source/f'case-{i}.npz') as z:
            for k in ('qpos','qvel','ctrl','qfrc_applied','xfrc_applied'):getattr(d,k)[:]=z['input_'+k]
        states.append(d)
    sources={**n['sources_sha256'],str(folder/'parallel_direction.json'):digest(folder/'parallel_direction.json')};report=dict(state='running',passed=False,records=[],complete_batched_physics_verified=False,cpu_speedup_verified=False);maxpos=maxvel=0.
    try:
        for row in n['records']:
            p=folder/row['file'];assert digest(p)==row['sha256'] and row['forced']==forced(row['step']);sources[str(p)]=digest(p)
            with np.load(p) as z:v={k:z[k].copy() for k in z.files}
            errors=[]
            for e,d in enumerate(states):
                mujoco.mj_step(model,d);pos=float(abs(v['state'][e,:57]-d.qpos).max());vel=float(abs(v['state'][e,57:111]-d.qvel).max());maxpos=max(maxpos,pos);maxvel=max(maxvel,vel)
                np.testing.assert_allclose(v['state'][e,111],d.time,rtol=0,atol=1e-15)
                if row['forced'] and row['forced'][e]:assert v['full_mask'][e]
                errors.append(dict(environment=e,qpos=pos,qvel=vel,passed=pos<1e-4 and vel<1e-3))
            report['records'].append(dict(step=row['step'],errors=errors,passed=all(r['passed'] for r in errors)));write_json(path,report)
        assert all(r['passed'] for r in report['records']),'Original continuous qpos 1e-4 / qvel 1e-3 bounds exceeded'
        report.update(state='checked',passed=True,sources_sha256=sources,steps=64,environments=256,maximum_qpos_error=maxpos,maximum_qvel_error=maxvel,independent_original_c_verified=True,continuous_physics_verified=True,forced_switch_steps=[8,16,32],scope='Four original states for 64 persistent full-physics steps, fixed original controls; broader coverage, traced execution and throughput remain pending')
    except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}',maximum_qpos_error=maxpos,maximum_qvel_error=maxvel);raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('BATCH_WORLD_CONTINUOUS_AUDIT_PASS',maxpos,maxvel,flush=True)

if __name__=='__main__':{'native':native,'audit':audit}[sys.argv[1]]()
