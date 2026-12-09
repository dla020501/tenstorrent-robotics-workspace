"""Measure packed broadphase gathering in the complete adaptive MuJoCo scene.

Same initial16-step timing as the immutable baseline, followed by a separate
32-step own-state trajectory reaching foot-ground contacts and an eight-step
forced switching check. All comparisons are outside native physics/timing.
"""
import argparse
import os
from pathlib import Path
import time
import traceback

import numpy as np

from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from . import mujoco_performance as benchmark


def prepare(identifier):
    from .mujoco_contact_variant import checked_native
    variant,_=checked_native()
    from .mujoco_dense_world import checked_native as checked_broadphase
    dense,_=checked_broadphase()
    c=benchmark.contract(identifier)
    files=[Path(__file__),Path(__file__).with_name('mujoco_adaptive_world.py'),
        Path(__file__).with_name('mujoco_contact_variant.py'),variant/'native.json',variant/'export.json',
        variant/'reference.json',variant/'contract.json']
    files.extend(variant/name/'codegen/graph_0/main.py' for name in ('constraints','newton','expand'))
    files.extend([Path(__file__).with_name('mujoco_dense_world.py'),Path(__file__).with_name('mujoco_broadphase_dense.py'),
        dense/'reference.json',dense/'export.json',dense/'native.json',dense/'codegen/graph_0/main.py'])
    c['inputs_sha256'].update({str(p):digest(p) for p in files})
    c.update(kind='adaptive-mujoco-contact-storage',methods=['adaptive'],
        broadphase_variant='dense-v1',adaptive_baseline_experiment='fullscene-adaptive-01',
        variant=str(variant),validation=dict(natural_steps=32,forced_switch_steps=8),
        baseline_experiment='fullscene-mujoco-01',full_scene_preserved=True)
    write_json(benchmark.directory(identifier)/'contract.json',c)
    return c


def validate_transitions(world,folder,model,initial):
    import mujoco
    from .decplm_rsl import native_physics_only
    from .decplm_replay_probe import BroadphaseOracle
    oracle=BroadphaseOracle(DATA/'decplm')
    result=[]
    for name,count in (('natural',32),('forced-switch',8)):
        world.reset(**initial);expected=benchmark.fresh(model)
        rows=[];positions=[];velocities=[];references=[];pair_flags=[];group_flags=[];geometry=[];rotations=[]
        for i in range(count):
            world.force_full=name=='forced-switch' and bool(i%2)
            with native_physics_only():info=world.step()
            mujoco.mj_step(model,expected)
            actual=world.read(('qpos','qvel','time'))
            pose=world.read(('geom_xpos','geom_xmat'))
            flags=[world.ttnn.to_torch(x).numpy().reshape(-1).copy() for x in world.last_broadphase]
            expected_flags=oracle.evaluate(pose['geom_xpos'],pose['geom_xmat'])
            pair_flags.append(flags[0]);group_flags.append(flags[1]);geometry.append(pose['geom_xpos']);rotations.append(pose['geom_xmat'])
            error=dict(qpos=float(abs(actual['qpos']-expected.qpos).max()),qvel=float(abs(actual['qvel']-expected.qvel).max()))
            positions.append(actual['qpos']);velocities.append(actual['qvel'])
            references.append(np.r_[expected.qpos,expected.qvel])
            row=dict(index=i,**info,errors=error);rows.append(row)
            # Publish raw data before any assertion, including a failing step.
            file=folder/(name+'-validation.npz')
            np.savez(file,qpos=np.array(positions),qvel=np.array(velocities),reference=np.array(references),
                pairs=np.array(pair_flags),groups=np.array(group_flags),geom_xpos=np.array(geometry),geom_xmat=np.array(rotations))
            write_json(folder/(name+'-validation.json'),dict(state='running',passed=False,steps=rows,output_sha256=digest(file)))
            for value,expected_flag in zip(flags,expected_flags):np.testing.assert_array_equal(value,expected_flag)
            row['all_original_broadphase_flags_exact']=True
            if not all(np.isfinite(v).all() for v in actual.values()):raise FloatingPointError('Nonfinite '+name+' trajectory')
            if error['qpos']>=1e-4 or error['qvel']>=1e-3:raise AssertionError(name+' frame disagrees with CPU: '+str(row))
            np.testing.assert_allclose(actual['time'],expected.time,rtol=0,atol=1e-7)
        storages={r['contact_storage'] for r in rows}
        if storages!={'g0','full'}:raise ValueError('Both actual NPU storage paths must be exercised in '+name)
        if name=='natural' and not any('g5' in r['active_groups'] and r['contact_storage']=='full' for r in rows):
            raise ValueError('Natural own-state trajectory did not exercise native foot-ground fallback')
        entry=dict(name=name,passed=True,steps=rows,file=file.name,output_sha256=digest(file),
            all_original_broadphase_flags_exact=True,maximum_position_error=max(r['errors']['qpos'] for r in rows),
            maximum_velocity_error=max(r['errors']['qvel'] for r in rows))
        write_json(folder/(name+'-validation.json'),dict(state='checked',**entry));result.append(entry)
    world.force_full=False
    return result


def native(identifier):
    from .mujoco_dense_world import MujocoDenseWorld
    from .decplm_rsl import native_physics_only
    import mujoco
    c=benchmark.checked(identifier);folder=benchmark.directory(identifier);path=folder/'adaptive.json'
    if c.get('kind')!='adaptive-mujoco-contact-storage' or c.get('broadphase_variant')!='dense-v1':
        raise ValueError('Require explicit dense broadphase measurement contract')
    cpu=read_json(folder/'cpu.json',{})
    if not cpu.get('passed') or cpu.get('contract_sha256')!=digest(folder/'contract.json'):
        raise ValueError('Require matching actual CPU reference timing')
    if path.exists():raise FileExistsError('Preserve previous adaptive measurement')
    report=dict(state='initializing',passed=False,pid=os.getpid(),method='adaptive',trials=[],validation=[],
        contract_sha256=digest(folder/'contract.json'),started_at=now(),task_success=False,speedup_verified=False,
        numerical_agreement_verified=False,physics_cpu_fallback=False)
    write_json(path,report);world=None;opened=time.perf_counter()
    try:
        world=MujocoDenseWorld();model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'))
        report.update(state='running',startup_seconds=time.perf_counter()-opened);write_json(path,report)
        with np.load(DATA/'decplm/initial.npz') as a:initial={k:a[k].copy() for k in ('qpos','qvel','ctrl')}
        if digest(folder/'cpu-final.npz')!=cpu.get('outputs_sha256'):raise ValueError('CPU measurement output changed')
        with np.load(folder/'cpu-final.npz') as a:expected={k:a[k].copy() for k in a.files}
        timings=[]
        for trial in range(c['trials']):
            world.reset(**initial)
            for _ in range(c['warmup_steps']):
                with native_physics_only():world.step()
            world.ttnn.synchronize_device(world.device)
            start=time.perf_counter();infos=[]
            with native_physics_only():
                for _ in range(c['steps_per_trial']):infos.append(world.step())
            submitted=time.perf_counter();world.ttnn.synchronize_device(world.device);finish=time.perf_counter()
            timings.append(finish-start);actual=world.read(('qpos','qvel','time'))
            file=folder/f'adaptive-trial-{trial}.npz';np.savez(file,**actual)
            errors={k:float(abs(actual[k]-expected[k]).max()) for k in ('qpos','qvel')}
            entry=dict(trial=trial,loop_seconds=timings[-1],host_loop_seconds=submitted-start,
                tail_synchronize_seconds=finish-submitted,errors=errors,file=file.name,output_sha256=digest(file),
                active_groups=sorted({g for item in infos for g in item['active_groups']}),
                storage_counts={key:sum(i['contact_storage']==key for i in infos) for key in ('g0','full')},
                newton_iterations=[i['newton_iterations'] for i in infos])
            report['trials'].append(entry);write_json(path,report)
            if not all(np.isfinite(v).all() for v in actual.values()):raise FloatingPointError('Nonfinite adaptive state')
            if errors['qpos']>=1e-4 or errors['qvel']>=1e-3:raise AssertionError('Adaptive MuJoCo disagrees with CPU: '+str(errors))
            np.testing.assert_allclose(actual['time'],expected['time'],rtol=0,atol=1e-7)
            print('ADAPTIVE_MUJOCO_TIMING',entry,flush=True)
        timing=benchmark.summary(timings,c['steps_per_trial'])
        report['timing']=timing;report['state']='validating-transitions';write_json(path,report)
        report['validation']=validate_transitions(world,folder,model,initial)
        ratio=cpu['timing']['median_seconds']/timing['median_seconds']
        adaptive=read_json(DATA/'decplm/mujoco-performance/fullscene-adaptive-01/adaptive.json',{})
        if not adaptive.get('passed'):raise ValueError('Missing preceding adaptive NPU baseline')
        previous=read_json(DATA/'decplm/mujoco-performance/fullscene-mujoco-01/program-traces.json',{})
        if not previous.get('passed'):raise ValueError('Missing original full-scene NPU timing baseline')
        report.update(state='checked',passed=True,runtime=world.runtime_metadata(),numerical_agreement_verified=True,
            cpu_seconds_over_npu_seconds=ratio,speedup_verified=ratio>1,
            baseline_report_sha256=digest(DATA/'decplm/mujoco-performance/fullscene-mujoco-01/program-traces.json'),
            previous_npu_seconds_over_adaptive_seconds=previous['timing']['median_seconds']/timing['median_seconds'],
            adaptive_baseline_report_sha256=digest(DATA/'decplm/mujoco-performance/fullscene-adaptive-01/adaptive.json'),
            adaptive_baseline_seconds_over_dense_seconds=adaptive['timing']['median_seconds']/timing['median_seconds'],
            actual_natural_storage_transition_verified=True,forced_switch_state_preservation_verified=True,
            performance_scope='Single full original scene initial held-control timing plus independent natural foot-ground/forced switching trajectories; no task/policy/batched-NPU speedup claim')
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
        if world is not None:
            file=folder/'adaptive-error-state.npz';np.savez(file,**world.read(('qpos','qvel','time')))
            report['error_output_sha256']=digest(file)
        raise
    finally:
        if world is not None:world.close()
        write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','cpu','native']);p.add_argument('--id',required=True);a=p.parse_args()
    if a.mode=='prepare':prepare(a.id)
    elif a.mode=='cpu':benchmark.cpu(a.id)
    else:native(a.id)
