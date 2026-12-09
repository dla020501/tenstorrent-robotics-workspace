"""Measure both adaptive contact paths in the original own-state trajectory.

Extra per-program synchronization is diagnostic, separate from speed benchmarks.
All native states evolve independently of the CPU shadow used after each step.
"""
import argparse
import os
from pathlib import Path
import time
import traceback

import numpy as np

from .storage import DATA,write_json,now
from .decplm_parameter_world import digest
from .mujoco_performance import checked,directory,fresh
from .mujoco_step_profile import TimedProgram


def run(identifier):
    c=checked(identifier)
    if c.get('kind')!='adaptive-mujoco-contact-storage':
        raise ValueError('Require the sealed adaptive full-scene experiment')
    folder=directory(identifier);path=folder/'profile.json'
    if path.exists():raise FileExistsError('Preserve preceding diagnostic profile')
    from .mujoco_adaptive_world import MujocoAdaptiveWorld
    from .decplm_rsl import native_physics_only
    import mujoco
    files=[Path(__file__),Path(__file__).with_name('mujoco_step_profile.py')]
    report=dict(state='initializing',passed=False,pid=os.getpid(),programs={},steps=32,
        profiler_kind='adaptive',inputs_sha256={str(p):digest(p) for p in files},
        contract_sha256=digest(folder/'contract.json'),step_measurements=[],by_storage={},
        scope='Extra synchronized program timings; not utilization or the uninstrumented CPU/NPU speed comparison',
        task_success=False,speedup_verified=False,started_at=now())
    world=None;write_json(path,report)
    try:
        world=MujocoAdaptiveWorld()
        model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));expected=fresh(model)
        with np.load(DATA/'decplm/initial.npz') as a:initial={k:a[k].copy() for k in ('qpos','qvel','ctrl')}
        world.reset(**initial)
        for _ in range(c['warmup_steps']):
            with native_physics_only():world.step()
            mujoco.mj_step(model,expected)
        cache={}
        def wrap(name,program):
            if id(program) not in cache:cache[id(program)]=TimedProgram(name,program,world,report['programs'])
            return cache[id(program)]
        world.stages={name:(wrap(name,p),info) for name,(p,info) in world.stages.items()}
        world.broadphase=wrap('broadphase',world.broadphase)
        for name,compact in (('g0',world.small_compact),('full',world.full_compact)):
            compact.programs={key:wrap(name+'-'+key,p) for key,p in compact.programs.items()}
        world.collisions={name:wrap('collision-'+name,p) for name,p in world.collisions.items()}
        report['state']='running';write_json(path,report)
        positions=[];velocities=[];references=[];clocks=[];total=0.
        file=folder/'profile-final.npz'
        for index in range(report['steps']):
            before={k:dict(v) for k,v in report['programs'].items()}
            start=time.perf_counter()
            with native_physics_only():info=world.step()
            world.ttnn.synchronize_device(world.device);elapsed=time.perf_counter()-start;total+=elapsed
            actual=world.read(('qpos','qvel','time'));mujoco.mj_step(model,expected)
            positions.append(actual['qpos']);velocities.append(actual['qvel']);clocks.append(actual['time'])
            references.append(np.r_[expected.qpos,expected.qvel,expected.time])
            errors=dict(qpos=float(abs(actual['qpos']-expected.qpos).max()),qvel=float(abs(actual['qvel']-expected.qvel).max()))
            row=dict(index=index,loop_seconds=elapsed,**info,errors=errors)
            report['step_measurements'].append(row)
            category=report['by_storage'].setdefault(info['contact_storage'],dict(steps=0,loop_seconds=0.,programs={}))
            category['steps']+=1;category['loop_seconds']+=elapsed
            for key,item in report['programs'].items():
                prior=before.get(key,dict(calls=0,synchronized_seconds=0.))
                if item['calls']==prior['calls']:continue
                part=category['programs'].setdefault(key,dict(calls=0,synchronized_seconds=0.))
                part['calls']+=item['calls']-prior['calls']
                part['synchronized_seconds']+=item['synchronized_seconds']-prior['synchronized_seconds']
            # Preserve each raw prefix before validating, including failures.
            np.savez(file,qpos=np.array(positions),qvel=np.array(velocities),time=np.array(clocks),reference=np.array(references))
            report['output_sha256']=digest(file);write_json(path,report)
            if not all(np.isfinite(v).all() for v in actual.values()):raise FloatingPointError('Nonfinite native state')
            if errors['qpos']>=1e-4 or errors['qvel']>=1e-3:raise AssertionError('Adaptive profile state differs from CPU: '+str(row))
            np.testing.assert_allclose(actual['time'],expected.time,rtol=0,atol=1e-7)
        if set(report['by_storage'])!={'g0','full'}:raise ValueError('Both native storage paths must actually run')
        if not any('g5' in r['active_groups'] and r['contact_storage']=='full' for r in report['step_measurements']):
            raise ValueError('Require actual native foot-ground transition')
        report.update(state='checked',passed=True,instrumented_loop_seconds=total,
            measured_program_seconds=sum(p['synchronized_seconds'] for p in report['programs'].values()),
            numerical_agreement_verified=True,physics_cpu_fallback=False,both_storage_paths_verified=True,
            maximum_position_error=max(r['errors']['qpos'] for r in report['step_measurements']),
            maximum_velocity_error=max(r['errors']['qvel'] for r in report['step_measurements']))
        print('ADAPTIVE_MUJOCO_PROFILE',report['by_storage'],flush=True)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc());raise
    finally:
        if world is not None:world.close()
        write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--id',required=True)
    run(parser.parse_args().id)
