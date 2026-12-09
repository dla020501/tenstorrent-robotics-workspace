"""Matched same-world timing of exact-C full/ground storage and independent C CPU."""
import argparse
import os
from pathlib import Path
import time
import numpy as np
from .storage import DATA,ROOT,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_performance import fresh,summary

ORDER=['baseline','optimized','optimized','baseline','baseline','optimized']


def directory():return DATA/'decplm/mujoco-adaptive/nativeccd-ground-timing-v2'


def checked_connected():
    from .mujoco_nativeccd_ground_status import status
    s=status(DATA.parent)
    if not s['connected_switching_verified']:raise ValueError('Require complete current expanded ground/C contact/switching physics proof')
    return s


def prepare():
    import mujoco
    checked_connected();d=directory();d.mkdir(parents=True,exist_ok=True)
    if (d/'contract.json').exists():raise FileExistsError('Preserve matched native CCD timing contract')
    connected=DATA/'decplm/mujoco-adaptive/nativeccd-ground-connected-v1';proof=read_json(connected/'contract.json')
    paths=[Path(__file__),ROOT/'tt_isaac/mujoco_nativeccd_runtime_world.py',ROOT/'tt_isaac/mujoco_performance.py',DATA/'decplm/initial.npz',
        connected/'contract.json',connected/'native.json',ROOT/'.venv-mjx/lib/python3.12/site-packages/mujoco/libmujoco.so.3.3.2']
    c=dict(passed=True,order=ORDER,steps_per_trial=32,warmup_steps=4,trials=3,batch_size=1,
        sources_sha256={**proof['sources_sha256'],**{str(p):digest(p) for p in paths}},
        timestep=.005,solver_iterations=50,qpos_absolute_bound=1e-4,qvel_absolute_bound=1e-3,
        model_dofs=54,model_geometries=118,original_pair_candidates=2402,original_shape_groups=185,
        full_solver_rows=24984,ground_solver_rows=246,full_observer_rows=37521,
        dtype=dict(cpu='float64 state initialized from float32 inputs',native='float32 state; device software FP64 native CCD'),
        scope='Single complete original adapted scene, held original initial controls; ABBAAB same-world resets; physics loop and final sync only; no policy/render/I/O/startup/warmup in timing',
        task_success=False,checked_at=now())
    write_json(d/'contract.json',c);return c


def checked():
    checked_connected();d=directory();c=read_json(d/'contract.json',{})
    if c.get('order')!=ORDER or not c.get('sources_sha256'):raise ValueError('Require declared same-world timing contract')
    for p,sha in c['sources_sha256'].items():
        if not Path(p).is_file() or digest(p)!=sha:raise ValueError('Native CCD timing source changed: '+p)
    return c


def cpu():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned original CPU required')
    c=checked();d=directory()
    if (d/'cpu.json').exists():raise FileExistsError('Preserve independent CPU timing')
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));times=[];states=[]
    for trial in range(3):
        data=fresh(model)
        for _ in range(c['warmup_steps']):mujoco.mj_step(model,data)
        start=time.perf_counter()
        for _ in range(c['steps_per_trial']):mujoco.mj_step(model,data)
        times.append(time.perf_counter()-start);states.append(np.r_[data.qpos,data.qvel])
    for state in states[1:]:np.testing.assert_array_equal(state,states[0])
    np.savez(d/'cpu-final.npz',qpos=data.qpos,qvel=data.qvel,time=data.time)
    r=dict(passed=True,timing=summary(times,c['steps_per_trial']),contract_sha256=digest(d/'contract.json'),
        output_sha256=digest(d/'cpu-final.npz'),task_success=False,checked_at=now())
    write_json(d/'cpu.json',r);print('NATIVECCD_GROUND_CPU_TIMING',r['timing'],flush=True);return r


def native():
    c=checked();d=directory();path=d/'native.json';cr=read_json(d/'cpu.json',{})
    if not cr.get('passed') or cr.get('contract_sha256')!=digest(d/'contract.json') or cr.get('output_sha256')!=digest(d/'cpu-final.npz'):
        raise ValueError('Require matching independent C CPU timing/state')
    if path.exists():raise FileExistsError('Preserve native CCD timing attempt')
    from .mujoco_nativeccd_runtime_world import MujocoNativeCCDRuntimeWorld as MujocoNativeCCDGroundWorld
    from .decplm_rsl import native_physics_only
    os.environ['TT_VISIBLE_DEVICES']='0';world=None
    report=dict(state='initializing',pid=os.getpid(),passed=False,trials=[],contract_sha256=digest(d/'contract.json'),
        physics_cpu_fallback=False,speedup_verified=False,task_success=False,started_at=now())
    write_json(path,report);start=time.perf_counter()
    try:
        world=MujocoNativeCCDGroundWorld();report.update(state='running',startup_seconds=time.perf_counter()-start);write_json(path,report)
        with np.load(DATA/'decplm/initial.npz') as a:initial={k:a[k].copy() for k in ('qpos','qvel','ctrl')}
        with np.load(d/'cpu-final.npz') as a:expected={k:a[k].copy() for k in a.files}
        for sequence,mode in enumerate(ORDER):
            world.reset(**initial);world.force_full=mode=='baseline'
            with native_physics_only():
                for _ in range(c['warmup_steps']):world.step()
            world.ttnn.synchronize_device(world.device);infos=[];start=time.perf_counter()
            with native_physics_only():
                for _ in range(c['steps_per_trial']):infos.append(world.step())
            world.ttnn.synchronize_device(world.device);elapsed=time.perf_counter()-start
            actual=world.read(('qpos','qvel','time'));file=d/f'trial-{sequence}-{mode}.npz';np.savez(file,**actual)
            errors={k:float(abs(actual[k]-expected[k]).max()) for k in ('qpos','qvel')}
            row=dict(sequence=sequence,mode=mode,seconds=elapsed,errors=errors,steps=infos,file=file.name,output_sha256=digest(file))
            report['trials'].append(row);write_json(path,report)
            if not all(np.isfinite(v).all() for v in actual.values()) or errors['qpos']>=c['qpos_absolute_bound'] or errors['qvel']>=c['qvel_absolute_bound']:
                raise AssertionError('Matched timing exceeds unchanged full-scene numeric bounds: '+str(row))
            np.testing.assert_allclose(actual['time'],expected['time'],rtol=0,atol=1e-7)
            storage='full' if mode=='baseline' else 'ground'
            if any(i['contact_storage']!=storage for i in infos) or not any('g5' in i['active_groups'] for i in infos):
                raise ValueError('Matched timing did not exercise the required loaded-foot path')
            print('NATIVECCD_GROUND_TIMING',sequence,mode,elapsed,errors,flush=True)
        baseline=summary([r['seconds'] for r in report['trials'] if r['mode']=='baseline'],32)
        optimized=summary([r['seconds'] for r in report['trials'] if r['mode']=='optimized'],32)
        ratio=cr['timing']['median_seconds']/optimized['median_seconds']
        report.update(state='checked',passed=True,numerical_agreement_verified=True,baseline=baseline,optimized=optimized,
            npu_baseline_seconds_over_optimized_seconds=baseline['median_seconds']/optimized['median_seconds'],
            cpu_seconds_over_npu_seconds=ratio,speedup_verified=ratio>1.,runtime=world.runtime_metadata())
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:
        if world is not None:world.close()
        write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','cpu','native']);a=p.parse_args();{'prepare':prepare,'cpu':cpu,'native':native}[a.mode]()
