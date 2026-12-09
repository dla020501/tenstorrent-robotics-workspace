"""Connected mutable full-scene execution and separate independent CPU audit.

The original 54 bodies, 118 geometries and all native contact/drive stages run
together. This is an integration gate, not an original randomized task run.
"""
import argparse
import os
import time

import numpy as np

from .storage import DATA,read_json,write_json,now


def record(steps=8):
    import mujoco
    from .decplm_parameter_core import case_models
    from .decplm_parameter_world import ParameterizedNpuWorld,digest
    from .decplm_rsl import native_physics_only
    root=DATA/'decplm';directory=root/'parameterized-connected';directory.mkdir(exist_ok=True)
    path=directory/'native.json'
    if path.exists():raise FileExistsError('Preserve the previous connected integration evidence')
    base=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'))
    model=case_models(base)[0][3]
    mujoco.mj_saveModel(model,str(directory/'properties.mjb'),None)
    report={'state':'initializing','pid':os.getpid(),'passed':False,'task_success':False,
        'physics_cpu_fallback':False,'original_domain_randomization_verified':False,
        'source_sha256':digest(__file__),'adapter_sha256':digest(__file__.replace('decplm_parameter_connected.py','decplm_parameter_world.py')),
        'asset_model_sha256':digest(root/'scene-mjx.mjb'),'property_model_sha256':digest(directory/'properties.mjb'),
        'steps':[],'started_at':now(),
        'scope':'Connected full original geometry with startup mass/inertia and reset gain changes; no task/DR/training credit'}
    world=None;started=time.perf_counter();write_json(path,report)
    try:
        world=ParameterizedNpuWorld(model)
        report.update(state='running',prepare_seconds=time.perf_counter()-started)
        high=np.zeros((2,9),dtype='float32');low=np.zeros((2,12),dtype='float32')
        high[:,3:]=.01;low[:,::3]=.02
        with np.load(root/'runtime/initial.npz') as archive:
            initial={name:archive[str(world.names[name])].copy() for name in ('qpos','qvel','ctrl')}
        captures=world.runtime_metadata()['trace_captures_by_program']
        for index in range(steps):
            if index==steps//2:
                gains=model.actuator_gainprm[world.arm_actuators,0].astype('float32')*1.1
                damping=-model.actuator_biasprm[world.arm_actuators,2].astype('float32')*.9
                # Keep reset gains inside the original authored ranges.
                gains=np.clip(gains,150.,250.);damping=np.clip(damping,18.75,31.25)
                world.set_gains(gains,damping,np.full((2,12),18.75,dtype='float32'),np.full((2,12),.625,dtype='float32'))
                with native_physics_only():world.reset(**initial)
                report['reset_verified']=True
            world.set_actions(high,low)
            before=world.read(('time','qpos','qvel'))
            with native_physics_only():info=world.step()
            after=world.read(('time','qpos','qvel','qacc','ctrl','qM','qfrc_smooth','qfrc_actuator',
                              'qfrc_constraint','contact.dist','contact.pos','contact.frame'))
            values={**{'before.'+key:value for key,value in before.items()},**after,
                'upper':high,'lower':low,'leg_stiffness':world.leg_stiffness_host,'leg_damping':world.leg_damping_host,
                'arm_stiffness':world.ttnn.to_torch(world.arm_stiffness).numpy().copy(),
                'arm_damping':world.ttnn.to_torch(world.arm_damping).numpy().copy()}
            values.update({'constraint.'+str(i):world.ttnn.to_torch(v).numpy().copy()
                           for i,v in enumerate(world.compact.programs['constraints'].output_slots)})
            values.update({'line.'+str(i):world.ttnn.to_torch(v).numpy().copy()
                           for i,v in enumerate(world.coupled_solver.programs['line'].output_slots)})
            if not all(np.isfinite(value).all() for value in values.values()):raise FloatingPointError('Non-finite connected state')
            filename=f'step-{index}.npz';np.savez(directory/filename,**values)
            # Synchronization must use the parameterized stages too. Compare
            # their kinematics/COM against the same independent C model later.
            with native_physics_only():world.synchronize_observations()
            synchronized=world.read(('xpos','xquat','subtree_com','geom_xpos','geom_xmat'))
            np.savez(directory/f'sync-{index}.npz',**synchronized)
            entry={**info,'index':index,'file':filename,'gain_phase':int(index>=steps//2)}
            report['steps'].append(entry);write_json(path,report);print('MUTABLE_CONNECTED_NATIVE',entry,flush=True)
        metadata=world.runtime_metadata()
        if metadata['trace_captures_by_program']!=captures:raise AssertionError('Reset/gain change recaptured physics traces')
        report.update(state='native_recorded',runtime=metadata,independent_comparison_pending=True,
            gains_and_reset_preserve_trace_captures=True)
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
    from .jax_parameter_mechanics import controller_reference,coupled_functions
    from .decplm_broadphase import metadata
    from .decplm_compact import subset_state
    from .jax_implicit_drive import specification
    from .jax_velocity_limits import source_limits
    from .jax_box_projection import functions as project_functions
    from .decplm_parameter_world import digest
    root=DATA/'decplm';directory=root/'parameterized-connected'
    native=read_json(directory/'native.json',{})
    if not (native.get('state')=='native_recorded' and len(native.get('steps',[]))>=8
            and native.get('reset_verified') and native.get('gains_and_reset_preserve_trace_captures')
            and native.get('source_sha256')==digest(__file__)
            and native.get('property_model_sha256')==digest(directory/'properties.mjb')):
        raise ValueError('Require complete current connected mutable native recordings')
    m=mujoco.MjModel.from_binary_path(str(directory/'properties.mjb'));d=mujoco.MjData(m)
    model=mjx.put_model(m);full=mjx.make_data(m);contact,groups,_=metadata(model,full)
    selected_ids=read_json(root/'compact/contract.json')['groups']
    selected_groups=[g for g in groups if g['id'] in selected_ids]
    state,selected,_=subset_state(full.replace(contact=contact),selected_groups)
    spec=specification(m);dofs,limits,_=source_limits(m)
    programs={name:jax.jit(fn) for name,fn in coupled_functions(model,state,spec,dofs,limits).items()}
    initialize,project=[jax.jit(fn) for fn in project_functions(m.nv,dofs,limits)]
    names=read_json(root/'runtime/schema.json')['names']
    with np.load(root/'runtime/initial.npz') as archive:
        materials={name:archive[str(names['contact.'+name])][selected].copy()
            for name in ('geom','friction','solref','solreffriction','solimp','includemargin')}
    control=read_json(root/'control/controller/controller-spec.json');arm=np.asarray(spec['dofs'])
    report={'state':'checking','passed':False,'task_success':False,'original_domain_randomization_verified':False,
        'native_report_sha256':digest(directory/'native.json'),'steps':[],
        'scope':'Independent C dynamics/contact rows/position integration and CPU coupled solve for connected native mutable physics; not PhysX TGS'}
    path=directory/'validation.json';write_json(path,report)
    try:
        for item in native['steps']:
            with np.load(directory/item['file']) as archive:s={key:archive[key].copy() for key in archive.files}
            actuators=np.asarray(read_json(root/'parameterized-core/reference.json')['selection']['arm_actuator_ids'])
            m.actuator_gainprm[actuators,0]=s['arm_stiffness'];m.actuator_biasprm[actuators,1]=-s['arm_stiffness'];m.actuator_biasprm[actuators,2]=-s['arm_damping']
            d.qpos[:]=s['before.qpos'];d.qvel[:]=s['before.qvel'];d.ctrl[:]=s['ctrl'];mujoco.mj_forward(m,d)
            expected_control=controller_reference(control,d.qpos,d.qvel,s['upper'],s['lower'],s['leg_stiffness'],s['leg_damping'])
            np.testing.assert_allclose(s['ctrl'],expected_control,rtol=1e-4,atol=1e-4)
            mass=np.empty((m.nv,m.nv));mujoco.mj_fullM(m,mass,d.qM)
            np.testing.assert_allclose(s['qM'],mass,rtol=1e-4,atol=1e-4)
            np.testing.assert_allclose(s['qfrc_smooth'],d.qfrc_smooth,rtol=1e-4,atol=1e-4)
            c={**materials,**{name:s['contact.'+name][selected] for name in ('dist','pos','frame')}}
            jac,weight,target=independent_rows(m,d,c,state.nl)
            for i,value,atol in ((0,jac,1e-4),(1,weight,1e-3),(2,target,1e-3)):
                np.testing.assert_allclose(s['constraint.'+str(i)],value,rtol=1e-4,atol=atol)
            for point in d.contact:
                mask=np.all(c['geom']==point.geom,axis=1)
                if point.dist<0 and (not mask.any() or not (c['dist'][mask]<0).any()):
                    raise AssertionError('Native geometry missed an independent C contact')
            signed_error=0.
            for pair in np.unique(c['geom'][c['dist']<0],axis=0):
                mask=np.all(c['geom']==pair,axis=1)
                error=abs(float(c['dist'][mask].min())-mujoco.mj_geomDistance(m,d,int(pair[0]),int(pair[1]),1.,None))
                signed_error=max(signed_error,error)
            if signed_error>=1e-4:raise AssertionError(('signed distance',signed_error))
            gain=[s['arm_stiffness'],s['arm_damping']]
            without,intercept,free=programs['prepare'](*gain,mass.astype('float32'),d.qfrc_smooth.astype('float32'),d.qpos.astype('float32'),d.qvel.astype('float32'),d.ctrl.astype('float32'))
            common=[mass.astype('float32'),without,free,intercept,c['friction'].astype('float32'),jac.astype('float32'),weight.astype('float32'),target.astype('float32'),d.qvel.astype('float32')]
            acc=jp.zeros(m.nv,dtype=jp.float32)
            for outer in range(50):
                proposed,metric=programs['proposal'](*gain,acc,*common);projected,active=initialize(proposed)
                for inner in range(256):
                    projected,active,done,_=project(proposed,metric,projected,active)
                    if bool(done):break
                else:raise AssertionError('Independent projection did not converge')
                outputs=programs['line'](*gain,acc,projected,*common);acc=outputs[0]
                if bool(outputs[4]):break
            else:raise AssertionError('Independent coupled solve did not converge')
            velocity=np.asarray(outputs[6],dtype='float64');qpos=d.qpos.copy();mujoco.mj_integratePos(m,qpos,velocity,m.opt.timestep)
            np.testing.assert_allclose(s['qvel'],velocity,rtol=1e-4,atol=1e-3)
            np.testing.assert_allclose(s['qpos'],qpos,rtol=1e-4,atol=1e-4)
            inertial=mass@s['qacc'];motor=s['line.3'];constraint=s['line.2']
            scale=max(1.,np.linalg.norm(inertial),np.linalg.norm(without),np.linalg.norm(motor),np.linalg.norm(constraint))
            balance=float(np.linalg.norm(inertial-np.asarray(without)-motor-constraint)/scale)
            endpoint=s['before.qpos'][spec['positions']]+spec['dt']*s['qvel'][arm]
            torque=np.clip(gain[0]*(s['ctrl'][spec['actuators']]-endpoint)-gain[1]*s['qvel'][arm],-spec['maximum'],spec['maximum'])
            np.testing.assert_allclose(motor[arm],torque,rtol=1e-4,atol=1e-4)
            excess=float(np.max(abs(s['qvel'][dofs])-limits))
            if balance>=1e-4 or excess>5e-6:raise AssertionError((balance,excess))
            d.qpos[:]=s['qpos'];d.qvel[:]=s['qvel'];mujoco.mj_forward(m,d)
            with np.load(directory/f"sync-{item['index']}.npz") as sync:
                for name in sync.files:
                    expected=getattr(d,name)
                    # C stores rotation matrices as flattened nine-component rows.
                    # Compare the same entries in the native MJX matrix layout.
                    np.testing.assert_allclose(sync[name],expected.reshape(sync[name].shape),rtol=1e-4,atol=1e-4)
            entry={'index':item['index'],'passed':True,'force_balance_relative_residual':balance,
                'signed_distance_max_error_m':signed_error,'position_max_error':float(abs(qpos-s['qpos']).max()),
                'velocity_max_error':float(abs(velocity-s['qvel']).max()),'speed_excess_rad_s':excess}
            report['steps'].append(entry);write_json(path,report);print('MUTABLE_CONNECTED_REFERENCE',entry,flush=True)
        report.update(state='checked',passed=True,independent_mutable_runtime_verified=True)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['record','compare']);args=parser.parse_args()
    record() if args.mode=='record' else compare()
