"""Persistent sixteen-environment trajectories, including forced full-solver switches."""
import fcntl,os,sys
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
def directory():return DATA/'decplm/mujoco-adaptive/batch16-distinct-v5'
CASES=list(range(0,64,4))


def forced(step):return [0,1,0,0]*4 if step==8 else [1]*16 if step==16 else [1,0,0,1]*4 if step==32 else None


def native():
    os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1'
    folder=directory();folder.mkdir(parents=True,exist_ok=True);path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve batch16 world attempt')
    hashes={str(Path(__file__)):digest(__file__)}
    for name,file in [('batch16-dynamics-trace-v2','audit.json'),('batch16-fallback-v1','audit.json'),('collision-parallel-v3','audit.json'),('batch-world-v1','outer_dot-proof.json'),('batch16-world-v1','proof.json'),('batch16-extra-contacts-v1','audit.json'),('private-actuation-v1','native-v2.json')]:
        p=folder.parent/name/file;a=read_json(p);assert a['passed'] and closed(a['sources_sha256']);hashes.update(a['sources_sha256']);hashes[str(p)]=digest(p)
    for name in ('mujoco_batch16_world_private_actuation.py','mujoco_batch16_world_v2.py','mujoco_batch_collision_runtime_v4.py'):
        p=ROOT/'tt_isaac'/name;hashes[str(p)]=digest(p)
    source=folder.parent/'batch-dynamics-v1';fixtures=[]
    for i in CASES:
        with np.load(source/f'case-{i}.npz') as z:fixtures.append({k:z[k].copy() for k in z.files})
    assert len({np.r_[v['input_qpos'],v['input_qvel']].tobytes() for v in fixtures})==16
    initial=np.stack([np.r_[v['input_qpos'].astype('float64'),v['input_qvel'].astype('float64'),0.] for v in fixtures])
    report=dict(state='running',passed=False,pid=os.getpid(),sources_sha256=hashes,records=[],initial_cases=CASES,physics_cpu_fallback=False,cpu_speedup_verified=False,complete_batched_physics_verified=False);device=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import torch,ttnn
            from .generated_runtime import device_only
            from .mujoco_batch16_world_private_actuation import BatchWorld
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
            assert TRACE_ALLOC_TRACKING
            device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),l1_small_size=32768,trace_region_size=1024*1024*1024)
            utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=ttnn.FabricConfig.DISABLED
            inputs=[ttnn.from_torch(torch.from_numpy(np.stack([v['input_'+k] for v in fixtures])),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device) for k in ('ctrl','qfrc_applied','xfrc_applied')]
            with np.load(source/'parameters.npz') as z:parameters={k:z[k].copy() for k in z.files}
            world=BatchWorld(device,utils,initial,parameters)
            with device_only(utils,allow_control_vector=2960,allow_control_scalars=True):world.prepare(inputs)
            for step in range(64):
                mask=forced(step)
                with device_only(utils,allow_control_vector=2960,allow_control_scalars=True):world(inputs,mask)
                raw=ttnn.to_torch(world.integrator.state).numpy().copy().view('float64');assert np.isfinite(raw).all()
                file=f'step-{step}.npz';np.savez_compressed(folder/file,state=raw,iterations=world.iterations,full_mask=np.asarray(world.mask),groups=np.asarray(world.flags).reshape(16,185));report['records'].append(dict(step=step,forced=mask,file=file,sha256=digest(folder/file)));write_json(path,report)
                if step%8==0:print('BATCH_WORLD_CONTINUOUS_NATIVE',step,flush=True)
            report.update(state='executed',passed=True,steps=64,environments=1024,trace_allocation_tracking=True,trace_replays=[p.replays for p in world.traced_programs])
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
    folder=directory();path=folder/'audit.json';n=read_json(folder/'native.json');source=folder.parent/'batch-dynamics-v1'
    if path.exists():raise FileExistsError('Preserve continuous independent C audit')
    assert n['passed'] and n['state']=='executed' and closed(n['sources_sha256']) and n['initial_cases']==CASES and [r['step'] for r in n['records']]==list(range(64))
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));states=[]
    for i in CASES:
        d=mujoco.MjData(model)
        with np.load(source/f'case-{i}.npz') as z:
            for k in ('qpos','qvel','ctrl','qfrc_applied','xfrc_applied'):getattr(d,k)[:]=z['input_'+k]
        states.append(d)
    sources={**n['sources_sha256'],str(folder/'native.json'):digest(folder/'native.json')};report=dict(state='running',passed=False,records=[],complete_batched_physics_verified=False,cpu_speedup_verified=False);maxpos=maxvel=0.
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
        report.update(state='checked',passed=True,sources_sha256=sources,steps=64,environments=1024,maximum_qpos_error=maxpos,maximum_qvel_error=maxvel,independent_original_c_verified=True,continuous_physics_verified=True,forced_switch_steps=[8,16,32],scope='Sixteen distinct original states for 64 persistent full-physics steps with original controls; distinct-state coverage and throughput remain pending')
    except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}',maximum_qpos_error=maxpos,maximum_qvel_error=maxvel);raise
    finally:write_json(path,{**report,'checked_at':now()})
    print('BATCH_WORLD_CONTINUOUS_AUDIT_PASS',maxpos,maxvel,flush=True)

if __name__=='__main__':{'native':native,'audit':audit}[sys.argv[1]]()
