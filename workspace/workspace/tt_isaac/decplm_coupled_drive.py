"""Actual-model validation for jointly solved contacts, drives and speed bounds."""
import argparse
import hashlib
import os
from pathlib import Path

import numpy as np

from .storage import DATA,read_json,write_json,now


def reference():
    os.environ['JAX_PLATFORMS']='cpu'
    import jax
    import jax.numpy as jp
    import mujoco
    from mujoco import mjx
    from .decplm_broadphase import metadata
    from .decplm_compact import subset_state
    from .jax_implicit_drive import specification
    from .jax_coupled_drive import functions,POLICY
    from .jax_velocity_limits import source_limits
    from .jax_box_projection import functions as box_functions
    root=DATA/'decplm';directory=root/'coupled-drive';directory.mkdir(exist_ok=True)
    model_c=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'))
    if np.any(model_c.dof_damping):raise ValueError('Audit nonzero passive damping before using the original implicit-drive model')
    model=mjx.put_model(model_c);full=mjx.make_data(model_c)
    contact,groups,_=metadata(model,full)
    identifiers=read_json(root/'compact/contract.json')['groups']
    state,_,_=subset_state(full.replace(contact=contact),[g for g in groups if g['id'] in identifiers])
    spec=specification(model_c);dofs,limits,names=source_limits(model_c)
    programs={name:jax.jit(fn,backend='cpu') for name,fn in functions(model,state,spec,dofs,limits).items()}
    initial_projection,project=box_functions(model.nv,dofs,limits)
    initial_projection=jax.jit(initial_projection,backend='cpu');project=jax.jit(project,backend='cpu')
    report={'state':'running','passed':False,'task_success':False,'policy':POLICY,'cases':[],
            'model_sha256':hashlib.sha256((root/'scene-mjx.mjb').read_bytes()).hexdigest(),
            'source_sha256':{name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                            for name in ('jax_coupled_drive.py','jax_implicit_drive.py','jax_velocity_limits.py',
                                         'jax_newton.py','jax_contact_solver.py','jax_box_projection.py')},
            'scope':'Fixed actual full-model contact systems; coupled endpoint force limits and speed constraints. No task trajectory or PhysX TGS equivalence',
            'drive_specification':{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in spec.items()}}
    path=directory/'reference.json';write_json(path,report)
    try:
        for number in range(537,541):
            source=root/f'failure-probe/policy-8582c1620d3643aa/step-{number-537}.npz'
            saved=np.load(source)
            mass,smooth=saved['newton.input.1'],saved['newton.input.2']
            qpos,velocity,ctrl=saved['before.qpos'],saved['before.qvel'],saved['ctrl']
            friction,jac,weight,target=[saved[f'newton.input.{i}'] for i in (4,5,6,7)]
            if len(friction)!=state.ncon:
                from .decplm_contact_layout import extend_recorded_system
                layout=read_json(directory/'recorded-contact-layout.json',{})
                if not layout.get('groups') or layout.get('limit_rows')!=state.nl:
                    raise ValueError('Preserve the actual recorded contact layout before expanding supported groups')
                friction,jac,weight,target=extend_recorded_system(friction,jac,weight,target,layout['groups'],
                    [g for g in groups if g['id'] in identifiers],state.nl,np.asarray(state.contact.friction))
                report['recorded_layout_extension']={'source_groups':[g['id'] for g in layout['groups']],
                    'target_groups':identifiers,'added_rows_inactive':True,
                    'scope':'Actual recorded systems existed before new shape support; omitted rows were broadphase-inactive and identically zero'}
            without,intercept,free=programs['prepare'](mass,smooth,qpos,velocity,ctrl)
            common=[mass,without,free,intercept,friction,jac,weight,target,velocity]
            if np.any(model_c.actuator_gaintype) or np.any(model_c.actuator_dyntype):
                raise ValueError('Audit changed original actuator types')
            joints=model_c.actuator_trnid[:,0]
            raw=(model_c.actuator_gainprm[:,0]*ctrl+model_c.actuator_biasprm[:,0]
                 +model_c.actuator_biasprm[:,1]*qpos[model_c.jnt_qposadr[joints]]
                 +model_c.actuator_biasprm[:,2]*velocity[model_c.jnt_dofadr[joints]])
            force=np.clip(raw,model_c.actuator_forcerange[:,0],model_c.actuator_forcerange[:,1])
            old_actuator=np.zeros(model.nv,dtype='float32');old_actuator[model_c.jnt_dofadr[joints]]=force
            np.savez(directory/f'case-{number}-inputs.npz',mass=mass,smooth=smooth,qpos=qpos,qvel=velocity,ctrl=ctrl,
                     friction=friction,jac=jac,weight=weight,target=target,old_actuator=old_actuator,
                     **{str(i):np.asarray(v) for i,v in enumerate(common)})
            acc=jp.zeros(model.nv,dtype=jp.float32);projection_sweeps=0;max_projection=0
            for count in range(50):
                proposed,metric=programs['proposal'](acc,*common)
                if np.any(abs(np.asarray(proposed)[dofs])>limits):
                    projected,active=initial_projection(proposed)
                    for inner in range(256):
                        projected,active,done,residual=project(proposed,metric,projected,active)
                        if bool(done):break
                    else:raise AssertionError(f'Coupled speed QP failed at {number}, outer {count}')
                    projection_sweeps+=inner+1;max_projection=max(max_projection,inner+1)
                else:projected=proposed
                outputs=programs['line'](acc,projected,*common);acc=outputs[0]
                if bool(outputs[4]):break
            actual=[np.asarray(v) for v in outputs]
            a,force,constraint,motor,done,balance,new_velocity=actual
            inertial=mass.astype('float64')@a
            residual=inertial-np.asarray(without,dtype='float64')-motor-constraint
            scale=max(1.,np.linalg.norm(inertial),np.linalg.norm(without),np.linalg.norm(motor),np.linalg.norm(constraint))
            independent_balance=float(np.linalg.norm(residual)/scale)
            torque_excess=float(np.max(abs(motor[spec['dofs']])-spec['maximum']))
            speed_excess=float(np.max(abs(new_velocity[dofs])-limits))
            item={'case':number,'iterations':count+1,'converged':bool(done),
                  'independent_force_balance_relative_residual':independent_balance,
                  'max_endpoint_motor_torque_Nm':float(np.max(abs(motor))),
                  'max_torque_excess_Nm':torque_excess,'max_speed_excess_rad_s':speed_excess,
                  'projection_sweeps':projection_sweeps,'maximum_projection_sweeps':max_projection,
                  'passed':bool(done) and independent_balance<1e-4 and torque_excess<1e-5 and speed_excess<5e-6}
            report['cases'].append(item)
            np.savez(directory/f'case-{number}-reference.npz',**{str(i):v for i,v in enumerate(actual)})
            write_json(path,report);print('CPU_COUPLED_DRIVE',item,flush=True)
        report.update(state='checked',passed=all(c['passed'] for c in report['cases']))
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:
        write_json(path,{**report,'checked_at':now()})
    return report


def export():
    import fcntl,site
    from .storage import device_lock_path
    root=DATA/'decplm';directory=root/'coupled-drive'
    reference=read_json(directory/'reference.json',{})
    if not reference.get('passed'):raise ValueError('Coupled actual-model CPU reference must pass before export')
    for name,digest in reference['source_sha256'].items():
        if hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Coupled CPU reference source changed: '+name)
    temporary=directory/f'tmp-{os.getpid()}';temporary.mkdir(exist_ok=True)
    os.environ.update(TT_VISIBLE_DEVICES='0',JAX_PLATFORMS='tt,cpu',TMPDIR=str(temporary))
    site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        import jax,mujoco
        from mujoco import mjx
        from tt_jax import codegen_py
        from .jax_linalg import install_tt_lowerings
        from .jax_mjx_compat import install
        from .decplm_broadphase import metadata
        from .decplm_compact import subset_state
        from .jax_implicit_drive import specification
        from .jax_coupled_drive import functions,advance_function
        from .jax_box_projection import functions as projection_functions
        from .jax_velocity_limits import source_limits
        cpu=jax.devices('cpu')[0]  # Discover the TT plugin before registering its lowerings.
        install_tt_lowerings();install()
        model_c=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'))
        with jax.default_device(cpu):
            model=mjx.put_model(model_c);full=mjx.make_data(model_c);contact,groups,_=metadata(model,full)
            identifiers=read_json(root/'compact/contract.json')['groups']
            state,_,_=subset_state(full.replace(contact=contact),[g for g in groups if g['id'] in identifiers])
            spec=specification(model_c);dofs,limits,_=source_limits(model_c)
            functions_=functions(model,state,spec,dofs,limits)
            functions_['project_initial'],functions_['project_step']=projection_functions(model.nv,dofs,limits)
            functions_['advance']=advance_function(model,state,spec)
        case=np.load(directory/'case-537-inputs.npz');common=[case[str(i)] for i in range(9)]
        zero=np.zeros(model.nv,dtype='float32');velocity=case['qvel']
        examples={'prepare':[case[key] for key in ('mass','smooth','qpos','qvel','ctrl')],
                  'proposal':[zero,*common],'line':[zero,velocity,*common],
                  'project_initial':[velocity],
                  'project_step':[velocity,np.eye(model.nv,dtype='float32'),velocity,zero],
                  'advance':[np.array(0.,dtype='float32'),case['qpos'],velocity,zero,zero,zero,zero]}
        contract={'model_sha256':reference['model_sha256'],'source_sha256':reference['source_sha256'],
                  'policy':reference['policy'],'programs':list(functions_),'task_success':False,
                  'advance_outputs':['time','qpos','qvel','qacc','qacc_warmstart','qfrc_actuator','qfrc_constraint'],
                  'input_selection':{'proposal':[0,1,2,4,5,6,7,8,9]},
                  'input_selection_reason':'TT codegen prunes the proposal free-acceleration argument, which its gradient and Hessian do not use',
                  'dofs':dofs.tolist(),'limits_rad_s':limits.tolist(),'state':'exporting'}
        write_json(directory/'contract.json',contract)
        for name,function in functions_.items():
            print('EXPORT_COUPLED_DRIVE',name,flush=True)
            codegen_py(function,*[jax.device_put(x,jax.devices('tt')[0]) for x in examples[name]],
                       compiler_options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'},
                       export_path=str(directory/name/'codegen'))
        write_json(directory/'contract.json',{**contract,'state':'exported','checked_at':now()})


def native():
    os.environ['TT_VISIBLE_DEVICES']='0'
    import fcntl,sys,time
    import mujoco,torch,ttnn
    from .storage import device_lock_path
    from .decplm_world import Program
    from .generated_runtime import device_only,RUNTIME_AUDIT_VERSION
    root=DATA/'decplm';directory=root/'coupled-drive'
    reference=read_json(directory/'reference.json',{});contract=read_json(directory/'contract.json',{})
    if not reference.get('passed') or contract.get('state')!='exported':raise ValueError('Coupled CPU/export gates are incomplete')
    if contract['source_sha256']!=reference['source_sha256']:raise ValueError('Coupled reference/export sources differ')
    for name,digest in contract['source_sha256'].items():
        if hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()!=digest:raise ValueError('Coupled source changed: '+name)
    if contract['model_sha256']!=hashlib.sha256((root/'scene-mjx.mjb').read_bytes()).hexdigest():raise ValueError('Coupled model changed')
    sys.path.insert(0,str(directory/'prepare/codegen/graph_0'));import utils
    torch.set_num_threads(1);device=None;started=time.perf_counter()
    report={'state':'running','passed':False,'task_success':False,'cases':[],
            'runtime_audit_version':RUNTIME_AUDIT_VERSION,'physics_cpu_fallback':False,
            'scope':reference['scope'],'model_sha256':contract['model_sha256'],'policy':contract['policy']}
    path=directory/'native.json';write_json(path,report)
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            programs={name:Program(directory/name/'codegen/graph_0',utils) for name in contract['programs']}
            report['graphs_sha256']={name:p.graph_sha256 for name,p in programs.items()}
            def upload(value):return ttnn.from_torch(torch.from_numpy(np.asarray(value).copy()),dtype=ttnn.float32,
                       layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            dofs=np.asarray(contract['dofs']);limits=np.asarray(contract['limits_rad_s'])
            m=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'))
            from .jax_implicit_drive import specification
            spec=specification(m)
            for case in reference['cases']:
                number=case['case'];source=np.load(directory/f'case-{number}-inputs.npz')
                data={key:upload(source[key]) for key in ('mass','smooth','qpos','qvel','ctrl','friction','jac','weight','target')}
                acc=upload(np.zeros(m.nv,dtype='float32'));projections=0
                zero_time=upload(np.asarray(0.,dtype='float32'));old_actuator=upload(source['old_actuator'])
                with device_only(utils,allow_control_scalars=True):
                    without,intercept,free=programs['prepare']([data[key] for key in ('mass','smooth','qpos','qvel','ctrl')])
                    common=[data['mass'],without,free,intercept,*[data[key] for key in ('friction','jac','weight','target','qvel')]]
                    for count in range(50):
                        arguments=[acc,*common]
                        proposed,metric=programs['proposal']([arguments[i] for i in contract['input_selection']['proposal']])
                        projected,active=programs['project_initial']([proposed])
                        for inner in range(256):
                            projected,active,done,residual=programs['project_step']([proposed,metric,projected,active])
                            projections+=1
                            if utils.get_scalar_from_tensor(done):break
                        else:raise AssertionError(f'Native coupled projection did not converge: case{number}/outer{count}')
                        outputs=programs['line']([acc,projected,*common]);acc=outputs[0]
                        if utils.get_scalar_from_tensor(outputs[4]):break
                    else:raise AssertionError('Native coupled force balance did not converge')
                    advanced=programs['advance']([zero_time,data['qpos'],data['qvel'],
                                                 acc,old_actuator,outputs[2],outputs[3]])
                actual=[ttnn.to_torch(x).numpy().copy() for x in outputs]
                prepared=ttnn.to_torch(without).numpy().copy()
                expected=np.load(directory/f'case-{number}-reference.npz')
                matches=all(np.allclose(actual[i],expected[str(i)],rtol=3e-4,atol=1e-2) for i in (0,1,2,3,6))
                inertial=source['mass'].astype('float64')@actual[0];residual=inertial-prepared-actual[2]-actual[3]
                balance=float(np.linalg.norm(residual)/max(1.,np.linalg.norm(inertial),np.linalg.norm(prepared),np.linalg.norm(actual[2]),np.linalg.norm(actual[3])))
                excess=float(np.max(abs(actual[6][dofs])-limits));torque=float(np.max(abs(actual[3][spec['dofs']])-spec['maximum']))
                qpos=source['qpos'].astype('float64').copy();mujoco.mj_integratePos(m,qpos,actual[6].astype('float64'),m.opt.timestep)
                advanced_values=[ttnn.to_torch(x).numpy().copy() for x in advanced]
                q_error=float(np.max(abs(advanced_values[1]-qpos)))
                actuator_expected=source['old_actuator'].copy();actuator_expected[spec['dofs']]=actual[3][spec['dofs']]
                actuator_error=float(np.max(abs(advanced_values[5]-actuator_expected)))
                entry={'case':number,'iterations':count+1,'projection_iterations':projections,'arrays_match':matches,
                       'force_balance_relative_residual':balance,'max_speed_excess_rad_s':excess,
                       'max_motor_torque_excess_Nm':torque,'max_independent_position_integration_error':q_error,
                       'max_actuator_recording_error':actuator_error,
                       'passed':matches and balance<1e-4 and excess<5e-6 and torque<1e-5 and q_error<1e-5 and actuator_error<1e-6}
                report['cases'].append(entry);write_json(path,report);print('NATIVE_COUPLED_DRIVE',entry,flush=True)
                np.savez(directory/f'case-{number}-native.npz',**{str(i):v for i,v in enumerate(actual)})
                if not entry['passed']:raise AssertionError(entry)
            report.update(state='checked',passed=True)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            write_json(path,{**report,'checked_at':now(),'wall_seconds':time.perf_counter()-started})
            if device is not None:ttnn.close_mesh_device(device)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['reference','export','run']);args=parser.parse_args()
    if args.mode=='export':export()
    else:
        result=reference() if args.mode=='reference' else native()
        raise SystemExit(0 if result['passed'] else 1)
