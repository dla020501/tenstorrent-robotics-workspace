"""Same-input and own-state full-scene verification of the corrected C box/ground world."""
import argparse
import os
from pathlib import Path

import numpy as np

from .storage import DATA,ROOT,read_json,write_json,now
from .decplm_parameter_world import digest


def directory():return DATA/'decplm/mujoco-adaptive/nativeccd-ground-connected-v1'


def sources():
    from .mujoco_nativeccd_box_world import require
    from .mujoco_cbox_scene import checked as checked_scene,directory as scene_directory
    from .mujoco_g293031_solver_device import directory as solver_directory
    checked_scene();require()
    previous=read_json(DATA/'decplm/mujoco-performance/fullscene-ground-interleaved-01/contract.json')
    files=[Path(__file__),ROOT/'tt_isaac/mujoco_cbox_world.py',ROOT/'tt_isaac/mujoco_cbox_layout.py',
        ROOT/'tt_isaac/mujoco_cbox_scene.py',ROOT/'tt_isaac/mujoco_cbox_solver_device.py']
    files += [scene_directory()/n for n in ('contract.json','native.json','audit.json','initial-expanded.npz','schema-expanded.json')]
    from .mujoco_cplane import directory as plane_directory, sources as plane_sources
    files += [Path(p) for p in plane_sources()]
    files += [ROOT/'tt_isaac/mujoco_cplane_world.py',plane_directory()/'reference.json',plane_directory()/'native.json']
    files += [solver_directory()/n for n in ('export.json','native.json')]
    files += [solver_directory()/n/'codegen/graph_0/main.py' for n in ('constraints','newton','expand')]
    from .mujoco_g29 import directory as g29_directory,sources as g29_sources
    from .mujoco_g29_runtime import directory as runtime_directory,runtime_sources
    from .mujoco_g293031_solver import directory as reference_directory
    files += [Path(p) for p in g29_sources()] + [Path(p) for p in runtime_sources()]
    files += [ROOT/'tt_isaac/mujoco_mesh_world.py',ROOT/'tt_isaac/mujoco_g293031_solver.py',ROOT/'tt_isaac/mujoco_g293031_solver_device.py']
    files += [g29_directory()/n for n in ('reference.json','export.json')]
    files += [runtime_directory()/'native.json',reference_directory()/'reference.json',reference_directory()/'metadata.npz']
    for group in ('g30','g31'):
        graph=DATA/('decplm/mujoco-adaptive/'+group+'-v1');runtime=DATA/('decplm/mujoco-adaptive/'+group+'-rowmajor-v1')
        files.extend(ROOT/('tt_isaac/mujoco_'+group+suffix) for suffix in ('.py','_runtime.py'))
        files.extend(graph/n for n in ('reference.json','export.json','codegen/graph_0/main.py'))
        files.append(runtime/'native.json')
    from .mujoco_nativeccd_scene import sources as previous_ccd_sources,directory as previous_ccd_directory
    from .mujoco_nativeccd_box_scene import sources as ccd_sources,directory as ccd_directory
    files += [ROOT/'tt_isaac/mujoco_nativeccd_world.py',ROOT/'tt_isaac/mujoco_nativeccd_box_world.py']
    files += [previous_ccd_directory()/n for n in ('contract.json','native.json','audit.json','metadata.npz')]
    files += [ccd_directory()/n for n in ('contract.json','native.json','audit.json','metadata.npz')]
    from .mujoco_nativeccd_ground_tiled_device import checked_native as checked_ground,sources as ground_sources,directory as ground_directory
    checked_ground()
    files += [ROOT/'tt_isaac/mujoco_nativeccd_ground_world.py',ground_directory()/'native.json']
    return {**previous['inputs_sha256'],**previous_ccd_sources(),**ccd_sources(),**ground_sources(),**{str(p):digest(p) for p in files}}


def prepare():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned independent C reference required')
    folder=directory();folder.mkdir(parents=True,exist_ok=True)
    if (folder/'contract.json').exists():raise FileExistsError('Preserve preceding connected proof')
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));cases=[];recorded={}
    for index,step in enumerate((462,463,476,550,1200,775,776,777,853,854,855,859,864,865)):
        source_run='mujoco-policy-g29-215592abadef428e' if step in (775,776,777,853,854,855,859,864,865) else 'mujoco-policy-ground-01'
        path=DATA/'decplm/rollouts'/source_run/'physics'/f'step-{step:05d}.npz';recorded[str(path)]=digest(path)
        with np.load(path) as a:initial=dict(qpos=a['before_qpos'].copy(),qvel=a['before_qvel'].copy(),ctrl=a['after_ctrl'].copy())
        data=mujoco.MjData(model)
        for name,value in initial.items():getattr(data,name)[:]=value
        mujoco.mj_step(model,data)
        file=folder/f'reference-{index}.npz'
        np.savez(file,**{'initial_'+n:v for n,v in initial.items()},**{n:getattr(data,n).copy() for n in ('qpos','qvel','qacc')})
        cases.append(dict(case=index,step=step,file=file.name))
    with np.load(DATA/'decplm/initial.npz') as a:initial={n:a[n].astype('float32') for n in ('qpos','qvel','ctrl')}
    data=mujoco.MjData(model)
    for name,value in initial.items():getattr(data,name)[:]=value
    positions=[];velocities=[]
    for _ in range(64):
        mujoco.mj_step(model,data);positions.append(data.qpos.copy());velocities.append(data.qvel.copy())
    np.savez(folder/'own-state-reference.npz',qpos=np.array(positions),qvel=np.array(velocities),**{'initial_'+n:v for n,v in initial.items()})
    c=dict(passed=True,cases=cases,own_state_steps=64,forced_switch_steps=16,sources_sha256=sources(),recorded_sources_sha256=recorded,
        files_sha256={p.name:digest(p) for p in folder.iterdir() if p.suffix=='.npz'},
        qpos_absolute_bound=1e-4,qvel_absolute_bound=1e-3,task_success=False,
        scope='Original full54DoF/118geom/36motor scene, fourteen actual contact states including ALL seven observed policy failures and64 own-state steps; no original-policy episode claim',checked_at=now())
    write_json(folder/'contract.json',c);print('CBOX_CONNECTED_PREPARED',len(cases),64,flush=True);return c


def checked():
    folder=directory();c=read_json(folder/'contract.json',{})
    if not c.get('passed') or c.get('sources_sha256')!=sources():raise ValueError('Connected scene source contract stale')
    for path,sha in c['recorded_sources_sha256'].items():
        if not Path(path).is_file() or digest(path)!=sha:raise ValueError('Actual contact state changed')
    for name,sha in c['files_sha256'].items():
        if Path(name).name!=name or digest(folder/name)!=sha:raise ValueError('CPU connected reference changed')
    return c


def native():
    c=checked();folder=directory();path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve corrected connected physical attempt')
    from .mujoco_nativeccd_ground_world import MujocoNativeCCDGroundWorld as MujocoCBoxWorld
    from .decplm_rsl import native_physics_only
    from .decplm_replay_probe import BroadphaseOracle
    report=dict(state='initializing',pid=os.getpid(),passed=False,cases=[],own_state=[],forced_switches=[],contract_sha256=digest(folder/'contract.json'),
        physics_cpu_fallback=False,full_physics_integration_verified=False,task_success=False,started_at=now())
    write_json(path,report);world=None;oracle=BroadphaseOracle(DATA/'decplm')
    def inspect(info,file):
        state=world.read(('qpos','qvel','qacc','geom_xpos','geom_xmat','efc_force','contact.frame'))
        flags=[world.ttnn.to_torch(v).numpy().reshape(-1).copy() for v in world.last_broadphase]
        expected=oracle.evaluate(state['geom_xpos'],state['geom_xmat'])
        np.savez(file,**state,pairs=flags[0],groups=flags[1])
        for value,reference in zip(flags,expected):np.testing.assert_array_equal(value,reference)
        if state['efc_force'].shape!=(37521,) or state['contact.frame'].shape!=(12495,3,3):
            raise ValueError('Force/sensor buffers dropped expanded contact rows')
        if not all(np.isfinite(v).all() for v in state.values()):raise FloatingPointError('Nonfinite corrected physical state')
        return state
    try:
        world=MujocoCBoxWorld();report['state']='running';write_json(path,report)
        for case in c['cases']:
            with np.load(folder/case['file']) as a:reference={k:a[k].copy() for k in a.files}
            world.reset(**{n:reference['initial_'+n] for n in ('qpos','qvel','ctrl')})
            with native_physics_only():info=world.step()
            file=folder/f"actual-{case['case']}.npz";state=inspect(info,file)
            error={n:float(abs(state[n]-reference[n]).max()) for n in ('qpos','qvel')}
            row=dict(case=case['case'],step=case['step'],errors=error,info=info,output_file=file.name,output_sha256=digest(file),
                all_original_broadphase_flags_exact=True,expanded_force_observation_shape_exact=True)
            report['cases'].append(row);write_json(path,report)
            if error['qpos']>=c['qpos_absolute_bound'] or error['qvel']>=c['qvel_absolute_bound']:
                raise AssertionError('Corrected same-input physics exceeds original bounds: '+str(row))
            row['passed']=True;print('CBOX_CONNECTED_SAME_INPUT',row,flush=True)
        with np.load(folder/'own-state-reference.npz') as a:reference={k:a[k].copy() for k in a.files}
        world.reset(**{n:reference['initial_'+n] for n in ('qpos','qvel','ctrl')})
        for index in range(c['own_state_steps']):
            with native_physics_only():info=world.step()
            file=folder/f'own-state-{index:03d}.npz';state=inspect(info,file)
            error={n:float(abs(state[n]-reference[n][index]).max()) for n in ('qpos','qvel')}
            row=dict(index=index,errors=error,info=info,output_file=file.name,output_sha256=digest(file),
                all_original_broadphase_flags_exact=True,expanded_force_observation_shape_exact=True)
            report['own_state'].append(row);write_json(path,report)
            if error['qpos']>=c['qpos_absolute_bound'] or error['qvel']>=c['qvel_absolute_bound']:
                raise AssertionError('Corrected own-state physics exceeds original bounds: '+str(row))
            row['passed']=True
            if index%8==0:print('CBOX_CONNECTED_OWN_STATE',index,error,flush=True)
        world.reset(**{n:reference['initial_'+n] for n in ('qpos','qvel','ctrl')})
        for index in range(c['forced_switch_steps']):
            world.force_full=bool(index%2)
            with native_physics_only():info=world.step()
            expected_storage='full' if index%2 else 'ground'
            if info['contact_storage']!=expected_storage:raise ValueError('Forced storage switch did not execute the declared branch')
            file=folder/f'forced-switch-{index:03d}.npz';state=inspect(info,file)
            error={n:float(abs(state[n]-reference[n][index]).max()) for n in ('qpos','qvel')}
            row=dict(index=index,storage=info['contact_storage'],errors=error,info=info,output_file=file.name,output_sha256=digest(file),
                all_original_broadphase_flags_exact=True,expanded_force_observation_shape_exact=True)
            report['forced_switches'].append(row);write_json(path,report)
            if error['qpos']>=c['qpos_absolute_bound'] or error['qvel']>=c['qvel_absolute_bound']:
                raise AssertionError('Forced storage switch exceeds unchanged original physical bounds: '+str(row))
            row['passed']=True
            print('NATIVECCD_GROUND_FORCED_SWITCH',index,info['contact_storage'],error,flush=True)
        world.force_full=False
        report.update(state='checked',passed=True,connected_physics_verified=True,forced_storage_switching_verified=True,runtime=world.runtime_metadata())
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:
        if world is not None:world.close()
        write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','native']);args=p.parse_args()
    {'prepare':prepare,'native':native}[args.mode]()
