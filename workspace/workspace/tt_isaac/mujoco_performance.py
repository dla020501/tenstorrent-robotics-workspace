"""Matched original-scene CPU/NPU physics measurements, separate from policy.

Keeps the complete adapted two-Go2+D1/payload model, its physics parameters,
initial conditions and held controls. Compilation/startup, readback, correctness
comparisons, policy, observations, rendering and file I/O are outside timing.
This is performance bring-up, not an adaptive task or Isaac compatibility proof.
"""
import argparse
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time
import traceback

import numpy as np

from .storage import DATA,ROOT,read_json,write_json,now
from .decplm_parameter_world import digest


def directory(identifier):
    import re
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',identifier):raise ValueError('Invalid MuJoCo performance identifier')
    return DATA/'decplm/mujoco-performance'/identifier


def contract(identifier,steps=16,warmup=4,trials=3):
    if not (1<=steps<=512 and 0<=warmup<=128 and 1<=trials<=9):raise ValueError('Invalid measurement lengths')
    path=directory(identifier)/'contract.json'
    if path.exists():raise FileExistsError('Preserve original performance contract')
    import mujoco
    root=DATA/'decplm';model=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'))
    if (model.nbody,model.ngeom,model.nv,model.nq,model.nu)!=(54,118,54,57,36):raise ValueError('Require complete original scene')
    checkout=ROOT/'mujoco'
    revision=subprocess.run(['git','-C',str(checkout),'rev-parse','HEAD'],capture_output=True,text=True,check=True).stdout.strip()
    files=[root/'scene-mjx.mjb',root/'initial.npz',root/'runtime/initial.npz',root/'runtime/schema.json',
        Path(__file__),Path(__file__).with_name('mujoco_phase_world.py'),Path(__file__).with_name('decplm_world.py'),
        Path(__file__).with_name('generated_runtime.py'),Path(__file__).with_name('jax_newton.py')]
    result=dict(id=identifier,created_at=now(),steps_per_trial=steps,warmup_steps=warmup,trials=trials,batch_size=1,
        model=dict(bodies=model.nbody,geometries=model.ngeom,positions=model.nq,dofs=model.nv,actuators=model.nu,
            timestep=float(model.opt.timestep),integrator=int(model.opt.integrator),solver=int(model.opt.solver),
            iterations=int(model.opt.iterations),tolerance=float(model.opt.tolerance)),
        mujoco_version=mujoco.__version__,upstream_checkout=str(checkout),upstream_revision=revision,
        upstream_is_installed_runtime=False,inputs_sha256={str(p):digest(p) for p in files},
        source_cylinder_adapter=read_json(root/'model-adapter.json'),
        timing_scope='Physics only, steady loop plus final synchronization; held initial controls; setup/reset/warmup/readback/comparison/policy/render/I/O excluded',
        dtype=dict(cpu='float64 state initialized from float32 inputs',npu='float32'),
        solver_scope='Same MuJoCo model settings/elliptic physical objective; existing NPU Newton uses supported parallel backtracking and smooth-acceleration initialization',
        speedup_verified=False,task_success=False)
    write_json(path,result);return result


def checked(identifier):
    path=directory(identifier)/'contract.json';value=read_json(path,{})
    if value.get('id')!=identifier or not value.get('inputs_sha256'):raise ValueError('Missing complete performance contract')
    for file,sha in value['inputs_sha256'].items():
        if not Path(file).is_file() or digest(file)!=sha:raise ValueError('Performance source/model changed: '+file)
    return value


def fresh(model):
    import mujoco
    data=mujoco.MjData(model)
    with np.load(DATA/'decplm/initial.npz') as a:
        for name in ('qpos','qvel','ctrl'):getattr(data,name)[:]=a[name].astype(np.float32)
    return data


def summary(seconds,steps):
    median=statistics.median(seconds)
    return dict(trial_seconds=seconds,median_seconds=median,physics_steps_per_second=steps/median,
        median_step_seconds=median/steps)


def cpu(identifier):
    import mujoco
    c=checked(identifier);folder=directory(identifier);path=folder/'cpu.json'
    if path.exists():raise FileExistsError('Preserve previous CPU performance evidence')
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'))
    if mujoco.__version__!=c['mujoco_version']:raise ValueError('MuJoCo CPU version changed')
    timings=[];states=[]
    for trial in range(c['trials']):
        data=fresh(model)
        for _ in range(c['warmup_steps']):mujoco.mj_step(model,data)
        start=time.perf_counter()
        for _ in range(c['steps_per_trial']):mujoco.mj_step(model,data)
        timings.append(time.perf_counter()-start)
        states.append((data.qpos.copy(),data.qvel.copy()))
    for a,b in zip(states[1:],states[:-1]):
        for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
    outputs=folder/'cpu-final.npz';np.savez(outputs,qpos=states[0][0],qvel=states[0][1],time=data.time)
    report=dict(state='checked',passed=True,method='mujoco-cpu',contract_sha256=digest(folder/'contract.json'),
        runtime=mujoco.__version__,host=platform.processor(),logical_cpus=os.cpu_count(),
        timing=summary(timings,c['steps_per_trial']),outputs_sha256=digest(outputs),speedup_verified=False,
        task_success=False,checked_at=now())
    write_json(path,report);print('ORIGINAL_SCENE_CPU_TIMING',report['timing'],flush=True);return report


def native(identifier,method):
    from .mujoco_phase_world import configure,MujocoPhaseWorld
    configure()
    c=checked(identifier);folder=directory(identifier);path=folder/(method+'.json')
    cpu_result=read_json(folder/'cpu.json',{})
    if not cpu_result.get('passed') or cpu_result.get('contract_sha256')!=digest(folder/'contract.json'):
        raise ValueError('Require matching actual CPU measurement')
    if path.exists():raise FileExistsError('Preserve previous NPU performance evidence')
    report=dict(state='initializing',passed=False,pid=os.getpid(),method=method,trials=[],
        contract_sha256=digest(folder/'contract.json'),task_success=False,speedup_verified=False,
        physics_cpu_fallback=False,started_at=now())
    world=None;write_json(path,report);opened=time.perf_counter()
    try:
        world=MujocoPhaseWorld(method)
        report.update(state='running',startup_seconds=time.perf_counter()-opened);write_json(path,report)
        with np.load(DATA/'decplm/initial.npz') as a:initial={k:a[k].copy() for k in ('qpos','qvel','ctrl')}
        with np.load(folder/'cpu-final.npz') as a:expected={k:a[k].copy() for k in a.files}
        if digest(folder/'cpu-final.npz')!=cpu_result.get('outputs_sha256'):raise ValueError('CPU output changed')
        timings=[]
        for trial in range(c['trials']):
            world.reset(**initial)
            for _ in range(c['warmup_steps']):world.step()
            world.ttnn.synchronize_device(world.device)
            start=time.perf_counter();infos=[]
            for _ in range(c['steps_per_trial']):infos.append(world.step())
            submitted=time.perf_counter();world.ttnn.synchronize_device(world.device);finish=time.perf_counter()
            timings.append(finish-start)
            actual=world.read(('qpos','qvel','time'))
            file=folder/(method+f'-trial-{trial}.npz');np.savez(file,**actual)
            errors={k:float(abs(actual[k]-expected[k]).max()) for k in ('qpos','qvel')}
            entry=dict(trial=trial,loop_seconds=timings[-1],host_loop_seconds=submitted-start,
                tail_synchronize_seconds=finish-submitted,errors=errors,file=file.name,output_sha256=digest(file),
                active_groups=sorted({g for item in infos for g in item['active_groups']}),
                newton_iterations=[item['newton_iterations'] for item in infos])
            report['trials'].append(entry);write_json(path,report)
            if not all(np.isfinite(v).all() for v in actual.values()):raise FloatingPointError('Nonfinite native state')
            if errors['qpos']>=1e-4 or errors['qvel']>=1e-3:raise AssertionError('NPU MuJoCo state differs from CPU: '+str(errors))
            np.testing.assert_allclose(actual['time'],expected['time'],rtol=0,atol=1e-7)
            print('ORIGINAL_SCENE_NPU_TIMING',method,entry,flush=True)
        timing=summary(timings,c['steps_per_trial']);speedup=cpu_result['timing']['median_seconds']/timing['median_seconds']
        report.update(state='checked',passed=True,timing=timing,runtime=world.runtime_metadata(),
            cpu_seconds_over_npu_seconds=speedup,speedup_verified=speedup>1.,
            numerical_agreement_verified=True,performance_scope='Single complete original adapted scene, held controls, short rollout; no policy/task/Isaac or batched-NPU claim')
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
        if world is not None:
            file=folder/(method+'-error-state.npz');np.savez(file,**world.read(('qpos','qvel','time')))
            report['error_output_sha256']=digest(file)
        raise
    finally:
        if world is not None:world.close()
        write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','cpu','native']);p.add_argument('--id',required=True)
    p.add_argument('--steps',type=int,default=16);p.add_argument('--warmup',type=int,default=4);p.add_argument('--trials',type=int,default=3)
    p.add_argument('--method',choices=['program-traces','phase-traces'],default='program-traces');a=p.parse_args()
    if a.mode=='prepare':contract(a.id,a.steps,a.warmup,a.trials)
    elif a.mode=='cpu':cpu(a.id)
    else:native(a.id,a.method)
