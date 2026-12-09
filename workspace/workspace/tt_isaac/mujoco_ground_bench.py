"""Interleaved full-scene timings with/without the foot-contact storage tier."""
import argparse
import os
from pathlib import Path
import time
import traceback

import numpy as np

from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from . import mujoco_performance as benchmark

ORDER=['baseline','optimized','optimized','baseline','baseline','optimized']


def prepare(identifier):
    from .mujoco_ground_world import require_ground
    d,_=require_ground()
    previous=benchmark.checked('fullscene-adaptive-dense-01')
    c=benchmark.contract(identifier,steps=32,warmup=4,trials=3)
    c['inputs_sha256'].update(previous['inputs_sha256'])
    files=[Path(__file__),Path(__file__).with_name('mujoco_ground_world.py'),
        Path(__file__).with_name('mujoco_ground_variant.py'),d/'reference.json',d/'export.json',d/'native.json',d/'contract.json']
    files.extend(d/name/'codegen/graph_0/main.py' for name in ('constraints','newton','expand'))
    c['inputs_sha256'].update({str(p):digest(p) for p in files})
    c.update(kind='ground-contact-interleaved',methods=['ground'],broadphase_variant='dense-v1',
        order=ORDER,validation=dict(natural_steps=32,forced_switch_steps=32),
        storage_tiers=dict(g0=216,ground=246,full=9690),full_scene_preserved=True,
        comparison_scope='Same physical world/programs/reset/control, ABBAAB order; only g5 storage selection changes')
    write_json(benchmark.directory(identifier)/'contract.json',c)
    return c


def validate(world,folder,model,initial):
    import mujoco
    from .decplm_rsl import native_physics_only
    from .decplm_replay_probe import BroadphaseOracle
    oracle=BroadphaseOracle(DATA/'decplm');world.ground_enabled=True;result=[]
    for name in ('natural','forced-switch'):
        world.reset(**initial);expected=benchmark.fresh(model);rows=[];states=[];references=[];poses=[];rotations=[];pairs=[];groups=[]
        for index in range(32):
            world.force_full=name=='forced-switch' and index%3==2
            world.force_ground=name=='forced-switch' and index%3==1
            with native_physics_only():info=world.step()
            actual=world.read(('qpos','qvel','time'));pose=world.read(('geom_xpos','geom_xmat'))
            flags=[world.ttnn.to_torch(x).numpy().reshape(-1).copy() for x in world.last_broadphase]
            shadow=oracle.evaluate(pose['geom_xpos'],pose['geom_xmat']);mujoco.mj_step(model,expected)
            states.append(np.r_[actual['qpos'],actual['qvel'],actual['time']]);references.append(np.r_[expected.qpos,expected.qvel,expected.time])
            poses.append(pose['geom_xpos']);rotations.append(pose['geom_xmat']);pairs.append(flags[0]);groups.append(flags[1])
            errors=dict(qpos=float(abs(actual['qpos']-expected.qpos).max()),qvel=float(abs(actual['qvel']-expected.qvel).max()))
            row=dict(index=index,**info,errors=errors);rows.append(row)
            file=folder/(name+'-validation.npz')
            np.savez(file,state=np.array(states),reference=np.array(references),geom_xpos=np.array(poses),geom_xmat=np.array(rotations),pairs=np.array(pairs),groups=np.array(groups))
            write_json(folder/(name+'-validation.json'),dict(state='running',passed=False,steps=rows,output_sha256=digest(file)))
            for a,b in zip(flags,shadow):np.testing.assert_array_equal(a,b)
            row['all_original_broadphase_flags_exact']=True
            if not all(np.isfinite(v).all() for v in actual.values()):raise FloatingPointError('Nonfinite '+name+' state')
            if errors['qpos']>=1e-4 or errors['qvel']>=1e-3:raise AssertionError('CPU trajectory disagreement: '+str(row))
            np.testing.assert_allclose(actual['time'],expected.time,rtol=0,atol=1e-7)
        storages={r['contact_storage'] for r in rows}
        required={'g0','g0-g5'} if name=='natural' else {'g0','g0-g5','full'}
        if storages!=required:raise ValueError('Missing actual storage paths: '+name+' '+str(storages))
        if not any('g5' in r['active_groups'] and r['contact_storage']=='g0-g5' for r in rows):raise ValueError('No actual native foot-contact optimized step')
        if name=='forced-switch' and not any('g5' in r['active_groups'] and r['contact_storage']=='full' for r in rows):
            raise ValueError('Full native fallback must also run with actual loaded foot contacts')
        entry=dict(name=name,passed=True,steps=rows,file=file.name,output_sha256=digest(file),all_original_broadphase_flags_exact=True,
            maximum_position_error=max(r['errors']['qpos'] for r in rows),maximum_velocity_error=max(r['errors']['qvel'] for r in rows))
        write_json(folder/(name+'-validation.json'),dict(state='checked',**entry));result.append(entry)
    world.force_full=False;world.force_ground=False
    return result


def native(identifier):
    from .mujoco_ground_world import MujocoGroundWorld
    from .decplm_rsl import native_physics_only
    import mujoco
    c=benchmark.checked(identifier);folder=benchmark.directory(identifier);path=folder/'ground.json'
    if c.get('kind')!='ground-contact-interleaved' or c.get('order')!=ORDER:raise ValueError('Require exact interleaved full-scene contract')
    cpu=read_json(folder/'cpu.json',{})
    if not cpu.get('passed') or cpu.get('contract_sha256')!=digest(folder/'contract.json') or digest(folder/'cpu-final.npz')!=cpu.get('outputs_sha256'):
        raise ValueError('Require matching actual full-scene CPU timing/output')
    if path.exists():raise FileExistsError('Preserve preceding interleaved measurement')
    report=dict(state='initializing',passed=False,pid=os.getpid(),method='ground',trials=[],baseline_trials=[],validation=[],
        order=ORDER,contract_sha256=digest(folder/'contract.json'),speedup_verified=False,task_success=False,
        numerical_agreement_verified=False,physics_cpu_fallback=False,started_at=now())
    world=None;write_json(path,report);opened=time.perf_counter()
    try:
        world=MujocoGroundWorld();model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'))
        report.update(state='running',startup_seconds=time.perf_counter()-opened);write_json(path,report)
        with np.load(DATA/'decplm/initial.npz') as a:initial={k:a[k].copy() for k in ('qpos','qvel','ctrl')}
        with np.load(folder/'cpu-final.npz') as a:expected={k:a[k].copy() for k in a.files}
        for sequence,method in enumerate(ORDER):
            world.ground_enabled=method=='optimized';world.force_full=False;world.force_ground=False;world.reset(**initial)
            for _ in range(c['warmup_steps']):
                with native_physics_only():world.step()
            world.ttnn.synchronize_device(world.device);infos=[];start=time.perf_counter()
            with native_physics_only():
                for _ in range(c['steps_per_trial']):infos.append(world.step())
            world.ttnn.synchronize_device(world.device);elapsed=time.perf_counter()-start
            actual=world.read(('qpos','qvel','time'));file=folder/f'ground-{sequence}-{method}.npz';np.savez(file,**actual)
            errors={k:float(abs(actual[k]-expected[k]).max()) for k in ('qpos','qvel')}
            counts={key:sum(i['contact_storage']==key for i in infos) for key in ('g0','g0-g5','full')}
            entry=dict(sequence=sequence,variant=method,loop_seconds=elapsed,errors=errors,storage_counts=counts,
                steps=infos,file=file.name,output_sha256=digest(file))
            report['trials' if method=='optimized' else 'baseline_trials'].append(entry);write_json(path,report)
            if not all(np.isfinite(v).all() for v in actual.values()):raise FloatingPointError('Nonfinite '+method+' state')
            if errors['qpos']>=1e-4 or errors['qvel']>=1e-3:raise AssertionError('CPU final state differs: '+str(entry))
            np.testing.assert_allclose(actual['time'],expected['time'],rtol=0,atol=1e-7)
            tier='g0-g5' if method=='optimized' else 'full'
            if not counts['g0'] or not counts[tier] or not any('g5' in i['active_groups'] and i['contact_storage']==tier for i in infos):
                raise ValueError('Timing must include actual loaded foot contact in '+tier)
            print('GROUND_MUJOCO_INTERLEAVED',sequence,method,elapsed,counts,errors,flush=True)
        timing=benchmark.summary([t['loop_seconds'] for t in report['trials']],c['steps_per_trial'])
        baseline=benchmark.summary([t['loop_seconds'] for t in report['baseline_trials']],c['steps_per_trial'])
        report.update(state='validating-transitions',timing=timing,baseline_timing=baseline);write_json(path,report)
        report['validation']=validate(world,folder,model,initial)
        ratio=cpu['timing']['median_seconds']/timing['median_seconds']
        report.update(state='checked',passed=True,numerical_agreement_verified=True,actual_ground_contact_timing_verified=True,
            actual_natural_storage_transition_verified=True,forced_switch_state_preservation_verified=True,
            interleaved_npu_seconds_over_ground_seconds=baseline['median_seconds']/timing['median_seconds'],
            cpu_seconds_over_npu_seconds=ratio,speedup_verified=ratio>1.,runtime=world.runtime_metadata(),
            performance_scope='ABBAAB same-world32-step full-scene trajectory including actual foot contacts; CPU comparison64 validation steps; no policy/task/batched-NPU claim')
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc());raise
    finally:
        if world is not None:world.close()
        write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','cpu','native']);parser.add_argument('--id',required=True)
    args=parser.parse_args()
    if args.mode=='prepare':prepare(args.id)
    elif args.mode=='cpu':benchmark.cpu(args.id)
    else:native(args.id)
