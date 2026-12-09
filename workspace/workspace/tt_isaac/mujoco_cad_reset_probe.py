"""Actual full-scene reset/observation check and immutable dynamics snapshot."""
import argparse
import os
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def directory():return DATA/'decplm/mujoco-adaptive/cad-private-reset-v1'


def sources():
    from .mujoco_cad_connected_v5 import checked
    c=checked()
    paths=[Path(__file__),ROOT/'tt_isaac/mujoco_cad_reset_world.py',
        DATA/'decplm/mujoco-adaptive/cad-connected-v5/contract.json',
        ROOT/'.venv-mjx/lib/python3.12/site-packages/mujoco/libmujoco.so.3.3.2']
    return {**c['sources_sha256'],**{str(p):digest(p) for p in paths}}


def prepare():
    import mujoco
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned independent C required')
    hashes=sources();folder=directory();folder.mkdir(parents=True,exist_ok=True)
    if (folder/'contract.json').exists():raise FileExistsError('Preserve reset reference')
    base=DATA/'decplm/mujoco-adaptive/cad-connected-v5';c=read_json(base/'contract.json');cases=[];inputs={}
    model=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'))
    for index,case in enumerate((24,14,23,0)):
        source=base/c['cases'][case]['file'];inputs[str(source)]=digest(source)
        with np.load(source) as a:initial={key:a['initial_'+key].copy() for key in ('qpos','qvel','ctrl')}
        data=mujoco.MjData(model)
        for key,value in initial.items():getattr(data,key)[:]=value
        mujoco.mj_forward(model,data)
        reset={key:getattr(data,key).copy() for key in ('qpos','qvel','geom_xpos','geom_xmat','xpos','xquat','site_xpos','site_xmat','ctrl')}
        data=mujoco.MjData(model)
        for key,value in initial.items():getattr(data,key)[:]=value
        mujoco.mj_step(model,data)
        name=f'case-{index}.npz';np.savez(folder/name,**initial,**{'reset_'+k:v for k,v in reset.items()},
            **{'step_'+k:getattr(data,k).copy() for k in ('qpos','qvel','qacc')})
        cases.append(dict(case=index,source_case=case,file=name))
    c=dict(passed=True,cases=cases,sources_sha256=hashes,inputs_sha256=inputs,
        files_sha256={p.name:digest(p) for p in folder.glob('*.npz')},native_verified=False,
        connected_physics_verified=False,task_success=False,checked_at=now(),
        scope='Four distinct original full-scene resets, observations before any step, then one held-control physical step; not a full trajectory or task pass')
    write_json(folder/'contract.json',c);return c


def checked():
    c=read_json(directory()/'contract.json',{})
    if (not c.get('passed') or c.get('sources_sha256')!=sources() or not closed(c.get('inputs_sha256'))
        or not closed({str(directory()/name):sha for name,sha in c.get('files_sha256',{}).items()})):
        raise ValueError('Current independent reset reference required')
    return c


def native():
    c=checked();folder=directory();path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve private-state reset attempt')
    from .mujoco_cad_reset_world import MujocoCADResetWorld
    from .decplm_rsl import native_physics_only
    report=dict(state='initializing',passed=False,pid=os.getpid(),cases=[],contract_sha256=digest(folder/'contract.json'),
        physics_cpu_fallback=False,connected_physics_verified=False,task_success=False,started_at=now())
    write_json(path,report);world=None
    reset_fields=('qpos','qvel','geom_xpos','geom_xmat','xpos','xquat','site_xpos','site_xmat','ctrl')
    step_fields=reset_fields+('qM','qfrc_bias','qfrc_passive','qfrc_actuator','qfrc_smooth','qfrc_constraint',
        'qacc_smooth','qacc','actuator_force','actuator_moment','efc_force')
    try:
        world=MujocoCADResetWorld();report['state']='running';write_json(path,report)
        for spec in c['cases']:
            with np.load(folder/spec['file']) as a:reference={key:a[key].copy() for key in a.files}
            world.reset(**{key:reference[key] for key in ('qpos','qvel','ctrl')})
            actual=world.read(reset_fields)
            private=world.ttnn.to_torch(world.precision_advance.detector.state).numpy().copy().view('float64').ravel()
            reset_file=f"reset-{spec['case']}.npz";np.savez(folder/reset_file,private=private,**actual)
            initial=np.r_[reference['qpos'].astype('float64'),reference['qvel'].astype('float64'),0.]
            np.testing.assert_array_equal(private,initial)
            errors={}
            for key,value in actual.items():
                expected=reference['reset_'+key].reshape(value.shape).astype('float32')
                errors[key]=float(abs(value-expected).max())
                np.testing.assert_allclose(value,expected,rtol=1e-6,atol=2e-7)
            with native_physics_only():info=world.step()
            after=world.read(step_fields)
            after['private']=world.ttnn.to_torch(world.precision_advance.detector.state).numpy().copy().view('float64').ravel()
            after['implicit_acceleration']=world.ttnn.to_torch(world.stages['implicit'][0].output_slots[0]).numpy().copy()
            name=f"step-{spec['case']}.npz";np.savez(folder/name,**after)
            step_errors={key:float(abs(after[key]-reference['step_'+key]).max()) for key in ('qpos','qvel')}
            if step_errors['qpos']>=1e-4 or step_errors['qvel']>=1e-3:
                raise AssertionError('Reset one-step physics exceeds unchanged original bounds')
            if after['efc_force'].shape!=(37521,) or not all(np.isfinite(value).all() for value in after.values()):
                raise ValueError('Complete finite original force/state buffers required')
            row=dict(case=spec['case'],passed=True,reset_errors=errors,step_errors=step_errors,info=info,
                reset_file=reset_file,reset_sha256=digest(folder/reset_file),file=name,output_sha256=digest(folder/name))
            report['cases'].append(row);write_json(path,report);print('CAD_PRIVATE_RESET_NATIVE',spec['case'],step_errors,flush=True)
        report.update(state='checked',passed=True,native_reset_verified=True,runtime=world.runtime_metadata())
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:
        if world is not None:world.close()
        write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('prepare','native'));args=p.parse_args()
    {'prepare':prepare,'native':native}[args.mode]()
