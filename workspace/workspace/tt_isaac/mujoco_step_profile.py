"""Synchronized program timings in the complete original MuJoCo NPU step.

Instrumented diagnostic only. Extra synchronization changes timing; the
uninstrumented performance measurements remain the CPU/NPU speed comparison.
"""
import argparse
import os
import time
import traceback

import numpy as np

from .storage import DATA,write_json,now
from .decplm_parameter_world import digest
from .mujoco_performance import checked,directory,fresh


class TimedProgram:
    def __init__(self,name,program,world,measurements):
        self.name=name;self.program=program;self.world=world;self.measurements=measurements

    def __getattr__(self,name):return getattr(self.program,name)

    def __call__(self,values):
        tt=self.world.ttnn;tt.synchronize_device(self.world.device)
        start=time.perf_counter();output=self.program(values);tt.synchronize_device(self.world.device)
        elapsed=time.perf_counter()-start
        item=self.measurements.setdefault(self.name,dict(calls=0,synchronized_seconds=0.))
        item['calls']+=1;item['synchronized_seconds']+=elapsed
        return output


def run(identifier,steps=4):
    c=checked(identifier);folder=directory(identifier);path=folder/'profile.json'
    if path.exists():raise FileExistsError('Preserve preceding MuJoCo timing profile')
    from .mujoco_phase_world import MujocoPhaseWorld
    from .decplm_rsl import native_physics_only
    import mujoco
    report=dict(state='initializing',passed=False,pid=os.getpid(),programs={},steps=steps,
        profiler_sha256=digest(__file__),contract_sha256=digest(folder/'contract.json'),
        scope='Extra synchronized program timings; not utilization or the uninstrumented CPU/NPU speed comparison',
        task_success=False,speedup_verified=False,started_at=now())
    world=None;write_json(path,report)
    try:
        world=MujocoPhaseWorld('program-traces')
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
        world.compact.programs={name:wrap('compact-'+name,p) for name,p in world.compact.programs.items()}
        world.newton=world.compact.programs['newton']
        world.collisions={name:wrap('collision-'+name,p) for name,p in world.collisions.items()}
        report['state']='running';write_json(path,report);total=0.
        for _ in range(steps):
            start=time.perf_counter()
            with native_physics_only():world.step()
            world.ttnn.synchronize_device(world.device);total+=time.perf_counter()-start
            mujoco.mj_step(model,expected)
        actual=world.read(('qpos','qvel','time'));file=folder/'profile-final.npz';np.savez(file,**actual)
        np.testing.assert_allclose(actual['qpos'],expected.qpos,rtol=0,atol=1e-4)
        np.testing.assert_allclose(actual['qvel'],expected.qvel,rtol=0,atol=1e-3)
        report.update(state='checked',passed=True,instrumented_loop_seconds=total,
            measured_program_seconds=sum(p['synchronized_seconds'] for p in report['programs'].values()),
            numerical_agreement_verified=True,physics_cpu_fallback=False,output_sha256=digest(file))
        print('MUJOCO_PROGRAM_TIMINGS',report['programs'],flush=True)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc());raise
    finally:
        if world is not None:world.close()
        write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--id',required=True);p.add_argument('--steps',type=int,default=4)
    a=p.parse_args()
    if not 1<=a.steps<=32:p.error('Require1..32 instrumented steps')
    run(a.id,a.steps)
