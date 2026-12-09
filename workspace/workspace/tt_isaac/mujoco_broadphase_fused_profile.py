"""Synchronized stage diagnostic after the paired full-scene timing passes."""
import os
from pathlib import Path
import time
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_broadphase_fused_bench import checked,directory
from .mujoco_step_profile import TimedProgram


class TimedCall:
    def __init__(self,name,target,world,measurements):
        self.name,self.target,self.world,self.measurements=name,target,world,measurements
    def __getattr__(self,key):return getattr(self.target,key)
    def __call__(self,*args):
        tt=self.world.ttnn;tt.synchronize_device(self.world.device);start=time.perf_counter()
        result=self.target(*args);tt.synchronize_device(self.world.device)
        row=self.measurements.setdefault(self.name,dict(calls=0,synchronized_seconds=0.))
        row['calls']+=1;row['synchronized_seconds']+=time.perf_counter()-start
        return result


class TimedMethods:
    def __init__(self,name,target,methods,world,measurements):
        self.target=target
        for method in methods:setattr(self,method,TimedCall(name+'-'+method,getattr(target,method),world,measurements))
    def __getattr__(self,key):return getattr(self.target,key)


def run():
    from .mujoco_broadphase_fused_timing_status import status
    c=checked();folder=directory();path=folder/'profile.json'
    if path.exists():raise FileExistsError('Preserve instrumented full-scene profile')
    if not status(folder)['measurement_verified']:raise ValueError('Independent paired timing must pass before profiling')
    from .mujoco_broadphase_fused_world import MujocoBroadphaseWorld
    from .decplm_rsl import native_physics_only
    sources={**c['sources_sha256'],str(Path(__file__)):digest(__file__),
        str(ROOT/'tt_isaac/mujoco_step_profile.py'):digest(ROOT/'tt_isaac/mujoco_step_profile.py'),
        str(folder/'native.json'):digest(folder/'native.json'),str(folder/'audit.json'):digest(folder/'audit.json')}
    report=dict(state='initializing',passed=False,pid=os.getpid(),sources_sha256=sources,
        contract_sha256=digest(folder/'contract.json'),workloads=[],steps=8,warmup_steps=4,
        physics_cpu_fallback=False,speedup_verified=False,task_success=False,
        scope='Additional synchronization around program calls and packing changes timing; diagnostic only, not paired latency or utilization',started_at=now())
    write_json(path,report);world=None;bucket={};wrapped=False
    try:
        world=MujocoBroadphaseWorld();world.force_full=False;world.force_original_newton=False
        for workload in c['workloads']:
            with np.load(folder/workload['initial_file']) as a:initial={k:a[k].copy() for k in a.files}
            with np.load(workload['reference_file']) as a:expected={k:a[k][11].copy() for k in ('qpos','qvel')}
            world.reset(**initial)
            for _ in range(4):
                with native_physics_only():world.step()
            if not wrapped:
                cache={}
                def wrap(name,program):
                    if id(program) not in cache:cache[id(program)]=TimedProgram(name,program,world,bucket)
                    return cache[id(program)]
                world.stages={name:(wrap(name,p),info) for name,(p,info) in world.stages.items()}
                world.broadphase=wrap('broadphase',world.broadphase)
                world.precision_advance=wrap('fp64-integrate',world.precision_advance)
                world.pre_constraints=wrap('selected-constraints',world.pre_constraints)
                world.pre_solver.linear=wrap('newton-linear',world.pre_solver.linear)
                world.pre_solver.search=wrap('newton-search',world.pre_solver.search)
                world.pre_solver.direction=TimedCall('newton-direction',world.pre_solver.direction,world,bucket)
                for label,compact in [('full',world.full_compact),('ground',world.ground_compact)]:
                    compact.programs={name:wrap(label+'-'+name,p) for name,p in compact.programs.items()}
                world.collisions={name:wrap('collision-'+name,p) for name,p in world.collisions.items()}
                world.selector=TimedMethods('selector',world.selector,('select',),world,bucket)
                world.material=TimedMethods('material',world.material,('gather','expand'),world,bucket);wrapped=True
            bucket.clear();infos=[];start=time.perf_counter()
            for _ in range(8):
                with native_physics_only():infos.append(world.step())
            world.ttnn.synchronize_device(world.device);seconds=time.perf_counter()-start
            actual=world.read(('qpos','qvel','efc_force','contact.frame'))
            file=workload['name']+'-profile-final.npz';np.savez_compressed(folder/file,**actual)
            errors={k:float(abs(actual[k]-expected[k]).max()) for k in ('qpos','qvel')}
            if any(errors[k]>=c[k+'_absolute_bound'] for k in errors) or not all(np.isfinite(v).all() for v in actual.values()):
                raise AssertionError('Instrumented profile must retain original state bounds')
            if actual['efc_force'].shape!=(37521,) or actual['contact.frame'].shape!=(12495,3,3):raise ValueError('Full observers required')
            kind,rows=('original',246) if workload['name']=='initial-ground' else ('packed64',228)
            if any((i['newton_storage'],i['newton_constraint_rows'])!=(kind,rows) for i in infos):raise ValueError('Declared diagnostic path must execute')
            programs={k:dict(v) for k,v in bucket.items()}
            report['workloads'].append(dict(workload=workload['name'],passed=True,programs=programs,
                instrumented_loop_seconds=seconds,measured_program_seconds=sum(v['synchronized_seconds'] for v in programs.values()),
                errors=errors,file=file,output_sha256=digest(folder/file),steps=infos))
            report['state']='running';write_json(path,report)
            print('FUSED_BROADPHASE_PROFILE',workload['name'],seconds,sorted(programs.items(),key=lambda x:x[1]['synchronized_seconds'],reverse=True)[:10],flush=True)
        report.update(state='checked',passed=True,numerical_agreement_verified=True)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:
        if world is not None:world.close()
        write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':run()
