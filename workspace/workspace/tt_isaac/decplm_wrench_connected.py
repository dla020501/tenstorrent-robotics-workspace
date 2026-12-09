"""Actual full-scene contact/drive/force integration, then independent audit.

Starts from a recorded native lift pose solely as an integration fixture. This
is not a task rollout and never receives task success or interval-event credit.
"""
import argparse
import os
import time

import numpy as np

from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest


def record():
    import mujoco
    from .decplm_parameter_core import case_models
    from .decplm_parameter_world import ParameterizedNpuWorld
    from .decplm_wrench_runtime import WrenchWorld,checked_native
    from .decplm_interval_events import specification
    from .decplm_rsl import native_physics_only
    checked_native()
    root=DATA/'decplm';directory=root/'interval-wrenches/connected';directory.mkdir(exist_ok=True)
    if (directory/'native.json').exists():raise FileExistsError('Preserve prior connected force evidence')
    m=case_models(mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb')))[0][3]
    mujoco.mj_saveModel(m,str(directory/'properties.mjb'),None)
    source=root/'rollouts/policy-c20d28a06f59491a/boundaries/control-297.npz'
    with np.load(source) as a:initial={key:a['physics.'+key].copy() for key in ('qpos','qvel','ctrl')}
    terms=specification(m);rng=np.random.default_rng(778);local=np.zeros((m.nbody,6),dtype='float32')
    for term in terms:local[term['body_ids'],:3]=rng.uniform(*term['force_range'],(len(term['body_ids']),3))
    report={'state':'initializing','pid':os.getpid(),'passed':False,'steps':[],
        'source_sha256':digest(__file__),'runtime_sha256':digest(__file__.replace('decplm_wrench_connected.py','decplm_wrench_runtime.py')),
        'property_model_sha256':digest(directory/'properties.mjb'),'initial_pose_sha256':digest(source),
        'physics_cpu_fallback':False,'task_success':False,'original_domain_randomization_verified':False,
        'scope':'Connected physical numeric fixture from actual native lift pose with external forces; no task/interval scheduling credit'}
    path=directory/'native.json';write_json(path,report);world=None;started=time.perf_counter()
    try:
        world=WrenchWorld(ParameterizedNpuWorld(m));world.reset(**initial);world.set_local_wrench(local)
        captures=world.runtime_metadata()['trace_captures_by_program']
        high=np.zeros((2,9),dtype='float32');low=np.zeros((2,12),dtype='float32')
        report['state']='running'
        for index in range(8):
            if index==4:
                world.reset(**initial);local[:,0]*=-1.;world.set_local_wrench(local)
            world.set_actions(high,low);before=world.read(('time','qpos','qvel'))
            with native_physics_only():info=world.step()
            after=world.read(('time','qpos','qvel','qacc','ctrl','qM','qfrc_smooth','xfrc_applied',
                              'qfrc_actuator','qfrc_constraint','contact.dist','contact.pos','contact.frame'))
            values={**{'before.'+key:value for key,value in before.items()},**after,'local_wrench':local.copy(),
                'arm_stiffness':world.ttnn.to_torch(world.arm_stiffness).numpy().copy(),
                'arm_damping':world.ttnn.to_torch(world.arm_damping).numpy().copy()}
            for name,program in [('constraint',world.compact.programs['constraints']),('line',world.coupled_solver.programs['line'])]:
                values.update({name+'.'+str(i):world.ttnn.to_torch(v).numpy().copy() for i,v in enumerate(program.output_slots)})
            if not all(np.isfinite(v).all() for v in values.values()):raise FloatingPointError('Non-finite forced full-scene state')
            filename=f'step-{index}.npz';np.savez(directory/filename,**values)
            entry={**info,'index':index,'file':filename};report['steps'].append(entry);write_json(path,report)
            print('FORCED_CONNECTED_NATIVE',entry,flush=True)
        runtime=world.runtime_metadata()
        if runtime['external_wrenches']['transport_calls']!=8 or runtime['trace_captures_by_program']!=captures:
            raise AssertionError('External forces/reset did not preserve native call/trace contract')
        report.update(state='native_recorded',runtime=runtime,independent_comparison_pending=True)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:
        write_json(path,{**report,'checked_at':now(),'wall_seconds':time.perf_counter()-started})
        if world is not None:world.close()


def compare():
    os.environ['JAX_PLATFORMS']='cpu'
    import jax
    import jax.numpy as jp
    import mujoco
    from mujoco import mjx
    from .decplm_parameter_contacts import independent_rows
    from .decplm_broadphase import metadata
    from .decplm_compact import subset_state
    from .jax_implicit_drive import specification
    from .jax_velocity_limits import source_limits
    from .jax_parameter_mechanics import coupled_functions
    from .jax_box_projection import functions as project_functions
    root=DATA/'decplm';directory=root/'interval-wrenches/connected';native=read_json(directory/'native.json',{})
    if not (native.get('state')=='native_recorded' and len(native.get('steps',[]))==8
            and native.get('source_sha256')==digest(__file__)
            and native.get('property_model_sha256')==digest(directory/'properties.mjb')):
        raise ValueError('Require complete current connected force native recordings')
    m=mujoco.MjModel.from_binary_path(str(directory/'properties.mjb'));d=mujoco.MjData(m)
    model=mjx.put_model(m);full=mjx.make_data(m);contact,groups,_=metadata(model,full)
    ids=read_json(root/'compact/contract.json')['groups'];groups=[g for g in groups if g['id'] in ids]
    state,selected,_=subset_state(full.replace(contact=contact),groups)
    spec=specification(m);dofs,limits,_=source_limits(m)
    programs={name:jax.jit(fn) for name,fn in coupled_functions(model,state,spec,dofs,limits).items()}
    initialize,project=[jax.jit(fn) for fn in project_functions(m.nv,dofs,limits)]
    names=read_json(root/'runtime/schema.json')['names']
    with np.load(root/'runtime/initial.npz') as a:materials={name:a[str(names['contact.'+name])][selected].copy()
        for name in ('geom','friction','solref','solreffriction','solimp','includemargin')}
    report={'state':'checking','passed':False,'steps':[],'task_success':False,
        'native_report_sha256':digest(directory/'native.json'),'physics_cpu_fallback':False,
        'source_sha256':digest(__file__),'original_domain_randomization_verified':False,
        'scope':'Independent C local-frame transport, generalized forces, mass/contacts and CPU coupled solve/integration of actual full native forced scene'}
    path=directory/'validation.json';write_json(path,report)
    try:
        for item in native['steps']:
            with np.load(directory/item['file']) as a:s={key:a[key].copy() for key in a.files}
            d.qpos[:]=s['before.qpos'];d.qvel[:]=s['before.qvel'];d.ctrl[:]=s['ctrl'];d.xfrc_applied.fill(0)
            mujoco.mj_forward(m,d)
            expected=np.concatenate((np.einsum('nij,nj->ni',d.xmat.reshape(-1,3,3),s['local_wrench'][:,:3]),
                                     np.einsum('nij,nj->ni',d.xmat.reshape(-1,3,3),s['local_wrench'][:,3:])),axis=1)
            np.testing.assert_allclose(s['xfrc_applied'],expected,rtol=1e-5,atol=1e-6)
            added=np.zeros(m.nv)
            for body in range(1,m.nbody):mujoco.mj_applyFT(m,d,expected[body,:3],expected[body,3:],d.xipos[body],body,added)
            smooth=d.qfrc_smooth+added
            np.testing.assert_allclose(s['qfrc_smooth'],smooth,rtol=1e-4,atol=1e-4)
            mass=np.empty((m.nv,m.nv));mujoco.mj_fullM(m,mass,d.qM)
            np.testing.assert_allclose(s['qM'],mass,rtol=1e-4,atol=1e-4)
            c={**materials,**{key:s['contact.'+key][selected] for key in ('dist','pos','frame')}}
            jac,weight,target=independent_rows(m,d,c,state.nl)
            for i,value,atol in ((0,jac,1e-4),(1,weight,1e-3),(2,target,1e-3)):
                np.testing.assert_allclose(s['constraint.'+str(i)],value,rtol=1e-4,atol=atol)
            gain=[s['arm_stiffness'],s['arm_damping']]
            without,intercept,free=programs['prepare'](*gain,mass.astype('float32'),smooth.astype('float32'),d.qpos.astype('float32'),d.qvel.astype('float32'),d.ctrl.astype('float32'))
            common=[mass.astype('float32'),without,free,intercept,c['friction'].astype('float32'),jac.astype('float32'),weight.astype('float32'),target.astype('float32'),d.qvel.astype('float32')]
            acc=jp.zeros(m.nv,dtype=jp.float32)
            for outer in range(50):
                proposed,metric=programs['proposal'](*gain,acc,*common);velocity,active=initialize(proposed)
                for inner in range(256):
                    velocity,active,done,_=project(proposed,metric,velocity,active)
                    if bool(done):break
                else:raise AssertionError('Independent forced projection did not converge')
                outputs=programs['line'](*gain,acc,velocity,*common);acc=outputs[0]
                if bool(outputs[4]):break
            else:raise AssertionError('Independent forced coupled solve did not converge')
            velocity=np.asarray(outputs[6],dtype='float64');qpos=d.qpos.copy();mujoco.mj_integratePos(m,qpos,velocity,m.opt.timestep)
            np.testing.assert_allclose(s['qvel'],velocity,rtol=1e-4,atol=1e-3)
            np.testing.assert_allclose(s['qpos'],qpos,rtol=1e-4,atol=1e-4)
            inertial=mass@s['qacc'];motor=s['line.3'];constraint=s['line.2']
            residual=float(np.linalg.norm(inertial-np.asarray(without)-motor-constraint)/max(1.,np.linalg.norm(inertial),np.linalg.norm(without),np.linalg.norm(motor),np.linalg.norm(constraint)))
            endpoint=s['before.qpos'][spec['positions']]+spec['dt']*s['qvel'][spec['dofs']]
            torque=np.clip(gain[0]*(s['ctrl'][spec['actuators']]-endpoint)-gain[1]*s['qvel'][spec['dofs']],-spec['maximum'],spec['maximum'])
            np.testing.assert_allclose(motor[spec['dofs']],torque,rtol=1e-4,atol=1e-4)
            excess=float(np.max(abs(s['qvel'][dofs])-limits))
            if residual>=1e-4 or excess>5e-6:raise AssertionError((residual,excess))
            entry={'index':item['index'],'passed':True,'force_balance_relative_residual':residual,
                'world_wrench_max_error':float(abs(s['xfrc_applied']-expected).max()),
                'position_max_error':float(abs(s['qpos']-qpos).max()),'velocity_max_error':float(abs(s['qvel']-velocity).max())}
            report['steps'].append(entry);write_json(path,report);print('FORCED_CONNECTED_REFERENCE',entry,flush=True)
        report.update(state='checked',passed=True,independent_forced_full_scene_verified=True)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['record','compare']);args=parser.parse_args()
    record() if args.mode=='record' else compare()
