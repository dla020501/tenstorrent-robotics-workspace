"""Full-model controller/coupled-contact gates for mutable reset gains.

Recorded original native contact systems are numerical fixtures only. This does
not change an active task, run physical domain randomization, or claim PhysX
equivalence. No original motor/speed limit is increased.
"""
import argparse
import hashlib
import os
from pathlib import Path

import numpy as np

from .storage import DATA,read_json,write_json,now
from .jax_parameter_mechanics import POLICY,controller_function,controller_reference,coupled_functions


def source_hashes():
    files=('jax_parameter_mechanics.py','decplm_parameter_mechanics.py','decplm_control.py',
           'jax_coupled_drive.py','jax_implicit_drive.py','jax_newton.py','jax_contact_solver.py',
           'jax_box_projection.py','jax_velocity_limits.py')
    return {name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in files}


def configuration():
    import mujoco
    from mujoco import mjx
    from .decplm_broadphase import metadata
    from .decplm_compact import subset_state
    from .jax_implicit_drive import specification
    from .jax_velocity_limits import source_limits
    root=DATA/'decplm';m=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'))
    if (m.nbody,m.ngeom,m.nq,m.nv,m.nu)!=(54,118,57,54,36):raise ValueError('Require the full original two-robot scene')
    model=mjx.put_model(m);full=mjx.make_data(m);contact,groups,_=metadata(model,full)
    selected=read_json(root/'compact/contract.json')['groups']
    state,_,_=subset_state(full.replace(contact=contact),[g for g in groups if g['id'] in selected])
    dofs,limits,_=source_limits(m)
    control=read_json(root/'control/controller/controller-spec.json')
    if len(control)!=36 or sum(bool(x['arm']) for x in control)!=12:
        raise ValueError('Original actuator ordering changed')
    return m,model,state,specification(m),dofs,limits,control


def gain_cases(spec):
    rng=np.random.default_rng(72);cases=[]
    for number in range(4):
        kp=1. if number==0 else .75 if number==1 else 1.25 if number==2 else None
        kd=1. if number==0 else 1.25 if number==1 else .75 if number==2 else None
        factors=lambda shape,x:np.full(shape,x,dtype='float32') if x is not None else rng.uniform(.75,1.25,shape).astype('float32')
        cases.append({'arm_stiffness':spec['stiffness']*factors((12,),kp),
            'arm_damping':spec['damping']*factors((12,),kd),
            'leg_stiffness':25*factors((2,12),kp),'leg_damping':.5*factors((2,12),kd)})
    return cases


def reference():
    os.environ['JAX_PLATFORMS']='cpu'
    import jax
    import jax.numpy as jp
    from .decplm_control import functions as original_control
    from .jax_coupled_drive import functions as original_coupled
    from .jax_box_projection import functions as projection_functions
    root=DATA/'decplm';directory=root/'parameterized-mechanics';directory.mkdir(exist_ok=True)
    model_c,model,state,spec,dofs,limits,control=configuration();configs=gain_cases(spec)
    controller=jax.jit(controller_function(control),backend='cpu')
    original_controller=original_control('controller')[1]
    programs={name:jax.jit(fn,backend='cpu') for name,fn in coupled_functions(model,state,spec,dofs,limits).items()}
    initial_projection,project=projection_functions(model.nv,dofs,limits)
    initial_projection=jax.jit(initial_projection,backend='cpu');project=jax.jit(project,backend='cpu')
    report={'state':'checking','passed':False,'policy':POLICY,'task_success':False,
        'model_sha256':hashlib.sha256((root/'scene-mjx.mjb').read_bytes()).hexdigest(),
        'input_configuration_sha256':{name:hashlib.sha256((root/name).read_bytes()).hexdigest()
            for name in ('compact/contract.json','runtime/schema.json','control/controller/controller-spec.json')},
        'source_sha256':source_hashes(),'controller_cases':[],'coupled_cases':[],
        'npu_mechanics_execution_verified':False,'original_domain_randomization_verified':False,
        'scope':'Original 36-actuator controller and full 54-DoF recorded native contact systems with dynamic leg/arm gains; independent motor envelopes, endpoint forces, force balance and speed bounds. No randomized task execution or PhysX equivalence'}
    path=directory/'reference.json';write_json(path,report);rng=np.random.default_rng(73)
    try:
        with np.load(root/'coupled-drive/case-537-inputs.npz') as a:base_qpos=a['qpos'].copy()
        nominal=[]
        for velocity_case in range(4):
            qpos=base_qpos.copy();velocity=rng.uniform(-.03,.03,model.nv).astype('float32')
            upper=rng.uniform(-3,3,(2,9)).astype('float32');lower=rng.uniform(-.02,.02,(2,12)).astype('float32')
            for row,joint in enumerate(control):
                if joint['arm']:continue
                qpos[joint['q']]=joint['home']+float(rng.uniform(-.01,.01))
                if velocity_case:velocity[joint['v']]=(1 if row%2 else -1)*(29.999 if velocity_case==1 else 40. if velocity_case==2 else 15.)
            for number,values in enumerate(configs):
                arguments=[qpos,velocity,upper,lower,values['leg_stiffness'],values['leg_damping']]
                actual=np.asarray(controller(*arguments)[0]);expected=controller_reference(control,*arguments)
                np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1e-5)
                if number==0:np.testing.assert_allclose(actual,original_controller(*arguments[:4]),rtol=1e-5,atol=1e-5)
                if velocity_case==0:
                    if number==0:nominal=actual
                    elif not np.max(abs(actual-nominal))>1e-3:raise AssertionError('Mutable leg gains were ignored')
                key=f'controller-{velocity_case}-{number}'
                np.savez(directory/(key+'.npz'),**{str(i):v for i,v in enumerate(arguments)},reference=expected)
                report['controller_cases'].append({'velocity_case':velocity_case,'gain_case':number,
                    'file':key+'.npz','max_error':float(np.max(abs(actual-expected))),'passed':True})
        write_json(path,report);print('DYNAMIC_GAIN_CONTROLLER_CPU',len(report['controller_cases']),'cases pass',flush=True)
        for original_case in range(537,541):
            with np.load(root/f'coupled-drive/case-{original_case}-inputs.npz') as archive:saved={k:archive[k].copy() for k in archive.files}
            mass,qpos,velocity,ctrl=[saved[k] for k in ('mass','qpos','qvel','ctrl')]
            error=ctrl[spec['actuators']]-qpos[spec['positions']]
            current_nominal=np.clip(spec['stiffness']*error-spec['damping']*velocity[spec['dofs']],-spec['maximum'],spec['maximum'])
            independent_without=saved['smooth'].astype('float64')-spec['selector'].astype('float64')@current_nominal
            for gain_case,values in enumerate(configs):
                kp,kd=values['arm_stiffness'],values['arm_damping']
                current=np.clip(kp*error-kd*velocity[spec['dofs']],-spec['maximum'],spec['maximum'])
                smooth=(independent_without+spec['selector'].astype('float64')@current).astype('float32')
                without,intercept,free=programs['prepare'](kp,kd,mass,smooth,qpos,velocity,ctrl)
                np.testing.assert_allclose(np.asarray(without),independent_without,rtol=1e-5,atol=1e-5)
                common=[mass,without,free,intercept,saved['friction'],saved['jac'],saved['weight'],saved['target'],velocity]
                static=original_coupled(model,state,{**spec,'stiffness':kp,'damping':kd},dofs,limits)
                nominal_prepare=jax.jit(static['prepare'],backend='cpu')(mass,smooth,qpos,velocity,ctrl)
                for a,b in zip((without,intercept,free),nominal_prepare):np.testing.assert_allclose(a,b,rtol=1e-4,atol=1e-4)
                acceleration=jp.zeros(model.nv,dtype=jp.float32);sweeps=0
                for iteration in range(50):
                    proposed,metric=programs['proposal'](kp,kd,acceleration,*common)
                    if np.any(abs(np.asarray(proposed)[dofs])>limits):
                        projected,active=initial_projection(proposed)
                        for inner in range(256):
                            projected,active,done,_=project(proposed,metric,projected,active)
                            if bool(done):break
                        else:raise AssertionError('Dynamic-gain speed projection did not converge')
                        sweeps+=inner+1
                    else:projected=proposed
                    outputs=programs['line'](kp,kd,acceleration,projected,*common);acceleration=outputs[0]
                    if bool(outputs[4]):break
                else:raise AssertionError('Dynamic-gain coupled contact/drive solve did not converge')
                acc,force,reaction,motor,done,balance,next_velocity=[np.asarray(v) for v in outputs]
                inertial=mass.astype('float64')@acc
                residual=inertial-independent_without-motor-reaction
                scale=max(1.,np.linalg.norm(inertial),np.linalg.norm(independent_without),np.linalg.norm(motor),np.linalg.norm(reaction))
                relative=float(np.linalg.norm(residual)/scale)
                endpoint=qpos[spec['positions']].astype('float64')+spec['dt']*next_velocity[spec['dofs']]
                independent_motor=np.clip(kp.astype('float64')*(ctrl[spec['actuators']]-endpoint)-kd*next_velocity[spec['dofs']],-spec['maximum'],spec['maximum'])
                endpoint_error=float(np.max(abs(independent_motor-motor[spec['dofs']])))
                torque_excess=float(np.max(abs(motor[spec['dofs']])-spec['maximum']))
                speed_excess=float(np.max(abs(next_velocity[dofs])-limits))
                if not (relative<1e-4 and endpoint_error<1e-4 and torque_excess<1e-5 and speed_excess<5e-6):
                    raise AssertionError((original_case,gain_case,relative,endpoint_error,torque_excess,speed_excess))
                key=f'coupled-{original_case}-{gain_case}'
                np.savez(directory/(key+'-inputs.npz'),stiffness=kp,damping=kd,mass=mass,smooth=smooth,qpos=qpos,qvel=velocity,ctrl=ctrl,
                    **{str(i):np.asarray(v) for i,v in enumerate(common)})
                np.savez(directory/(key+'-reference.npz'),**{str(i):np.asarray(v) for i,v in enumerate(outputs)})
                item={'original_case':original_case,'gain_case':gain_case,'prefix':key,'iterations':iteration+1,
                    'projection_sweeps':sweeps,'independent_force_balance_relative_residual':relative,
                    'independent_endpoint_motor_error_Nm':endpoint_error,'max_torque_excess_Nm':torque_excess,
                    'max_speed_excess_rad_s':speed_excess,'passed':True}
                report['coupled_cases'].append(item);write_json(path,report);print('DYNAMIC_GAIN_COUPLED_CPU',item,flush=True)
        report['fixtures_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.glob('*.npz')
                                   if not p.name.endswith('-native.npz')}
        report.update(state='checked',passed=True)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['reference']);parser.parse_args()
    result=reference();raise SystemExit(0 if result['passed'] else 1)
