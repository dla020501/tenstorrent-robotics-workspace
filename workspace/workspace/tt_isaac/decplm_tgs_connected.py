"""Continuous original-scene native TGS physics, then independent C++ replay.

Starts from an actual prior task checkpoint and replays its recorded commands.
This is an eight-physical-step connected validation, not task success evidence.
"""
import argparse
import json
import os
from pathlib import Path
import traceback

import numpy as np

from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest


SOURCE_RUN='policy-0e2d617e4e554a99'


def record():
    os.environ.update(TT_VISIBLE_DEVICES='0',TT_ISAAC_GRAPH_TRACE='1',TT_ISAAC_COMPACT_CONTACTS='1',
        TT_ISAAC_BROADPHASE_VARIANT='flat2d',TT_ISAAC_DYNAMICS_VARIANT='flat2d',TT_ISAAC_COUPLED_DRIVES='1',
        TT_ISAAC_JOINT_SPEED_LIMITS='1',TT_ISAAC_AUDIT_BROADPHASE='0',TT_METAL_TRACE_ALLOC_TRACKING='1')
    import mujoco
    from .decplm_wrench_runtime import WrenchWorld
    from .decplm_tgs_world import TgsWorld,checked_native,create_core_world
    from .decplm_materials import MaterialBuckets
    from .decplm_rsl import native_physics_only
    checked_native()
    root=DATA/'decplm';directory=root/'tgs-island/connected';directory.mkdir(exist_ok=True)
    if (directory/'native.json').exists():raise FileExistsError('Preserve previous connected TGS recording')
    origin=root/'rollouts'/SOURCE_RUN
    model=mujoco.MjModel.from_binary_path(str(origin/'startup-properties.mjb'))
    source=origin/'boundaries/control-318.npz'
    with np.load(source) as a:s={k:a[k].copy() for k in a.files}
    model.actuator_gainprm[:]=s['property.actuator_gainprm'];model.actuator_biasprm[:]=s['property.actuator_biasprm']
    mujoco.mj_saveModel(model,str(directory/'properties.mjb'),None)
    material=MaterialBuckets(model,seed=531);write_json(directory/'material-state.json',material.snapshot())
    np.savez(directory/'material-inputs.npz',properties=material.properties,modes=material.modes)
    arms=[i for i in range(model.nu) if '/arm_' in model.actuator(i).name]
    commands=[]
    for control in (319,320):
        p=origin/f'boundaries/control-{control}.npz'
        with np.load(p) as a:commands.append(dict(control=control,upper=a['env.upper_actions'][0].copy(),lower=a['env.lower_actions'][0].copy(),source_sha256=digest(p)))
    report=dict(state='initializing',pid=os.getpid(),passed=False,steps=[],source_run=SOURCE_RUN,
        initial_boundary=318,initial_boundary_sha256=digest(source),property_model_sha256=digest(directory/'properties.mjb'),
        runtime_sha256=digest(Path(__file__).with_name('decplm_tgs_world.py')),recorder_sha256=digest(__file__),
        task_success=False,adaptive_policy_evaluation_verified=False,tgs_task_runtime_verified=False,
        complete_physx_tgs_verified=False,physics_cpu_fallback=False,
        scope='Continuous native full-scene TGS physics from actual lift/move checkpoint with two recorded real controller action pairs; numeric connected validation, not a new policy task evaluation')
    path=directory/'native.json';write_json(path,report);world=None;base=None
    try:
        base=WrenchWorld(create_core_world(model,s['property.leg_stiffness'],s['property.leg_damping']))
        base.set_gains(model.actuator_gainprm[arms,0],-model.actuator_biasprm[arms,2],s['property.leg_stiffness'],s['property.leg_damping'])
        base.reset(qpos=s['physics.qpos'],qvel=s['physics.qvel'],ctrl=s['physics.ctrl'])
        base.set_local_wrench(s['property.local_wrench'])
        world=TgsWorld(base,model,material)
        report['state']='running';write_json(path,report)
        for index in range(8):
            command=commands[index//4]
            if index%4==0:world.set_actions(command['upper'],command['lower'])
            before=world.read(('time','qpos','qvel'))
            with native_physics_only():info=world.step()
            after=world.read(('time','qpos','qvel','qacc','ctrl','qM','qfrc_smooth','qfrc_actuator','qfrc_constraint',
                'xfrc_applied','contact.dist','contact.pos','contact.frame','geom_xpos','geom_xmat','contact_body_force','tgs_pair_flags','tgs_group_flags'))
            values={**{'before.'+k:v for k,v in before.items()},**after,'upper':command['upper'],'lower':command['lower'],
                'local_wrench':s['property.local_wrench'],'leg_stiffness':s['property.leg_stiffness'],'leg_damping':s['property.leg_damping']}
            values.update({'frame.'+name:world.ttnn.to_torch(value).numpy().copy() for name,value in world.last_frame.items()})
            values['prepared_manager_ids']=np.array([p['info']['id'] for p in world.last_prepared],np.int32)
            if not all(np.isfinite(v).all() for v in values.values()):raise FloatingPointError('Nonfinite connected TGS state')
            file=f'step-{index}.npz';np.savez(directory/file,**values)
            report['steps'].append(dict(index=index,file=file,output_sha256=digest(directory/file),command_control=command['control'],command_sha256=command['source_sha256'],**info))
            write_json(path,report);print('CONTINUOUS_NATIVE_ORIGINAL_TGS_STEP',report['steps'][-1],flush=True)
        metadata=world.runtime_metadata()
        if metadata['tgs_runtime']['physical_steps']!=8 or metadata['tgs_runtime']['position_substeps']!=32:
            raise AssertionError('Continuous TGS native physical/substep counters changed')
        report.update(state='native_recorded',runtime=metadata,independent_comparison_pending=True)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
        if world is not None:
            np.savez(directory/'error-state.npz',**world.read(('qpos','qvel','geom_xpos','geom_xmat')))
        raise
    finally:
        write_json(path,{**report,'checked_at':now()})
        if world is not None:world.close()
        elif base is not None:base.close()
    return report


def compare():
    os.environ['JAX_PLATFORMS']='cpu'
    import mujoco
    from . import physx_tgs_island_oracle as cpp
    from . import physx_tgs_row_oracle as row
    from . import physx_patch_oracle as patch
    from .physx_material_oracle import build as material_oracle,combine
    from .decplm_tgs_island_reference import prepare_reference
    from .jax_parameter_mechanics import controller_reference
    from .decplm_control import functions
    from .jax_velocity_limits import source_limits
    root=DATA/'decplm';directory=root/'tgs-island/connected';native=read_json(directory/'native.json',{})
    if not (native.get('state')=='native_recorded' and len(native.get('steps',[]))==8
            and native.get('property_model_sha256')==digest(directory/'properties.mjb')
            and native.get('runtime_sha256')==digest(Path(__file__).with_name('decplm_tgs_world.py'))
            and native.get('recorder_sha256')==digest(__file__)):
        raise ValueError('Require complete current continuous native TGS recording')
    m=mujoco.MjModel.from_binary_path(str(directory/'properties.mjb'));d=mujoco.MjData(m)
    schema=read_json(root/'runtime/schema.json')
    with np.load(root/'runtime/initial.npz') as a:pairs=a[str(schema['names']['contact.geom'])].astype(np.int32)
    keys,inverse=np.unique(pairs,axis=0,return_inverse=True);groups=[np.flatnonzero(inverse==i) for i in range(len(keys))]
    driver_pairs=np.concatenate([pairs[g['contact_start']:g['contact_stop']:g['slots_per_pair']] for g in schema['groups']])
    aabb=m.geom_aabb.copy();is_plane=m.geom_type==0;aabb[is_plane]=0
    bi=m.geom_bodyid[keys][:,::-1];dofs,speed_values,_=source_limits(m);speed_map=dict(zip(dofs,speed_values))
    joints=np.flatnonzero(m.jnt_type==3);jdof=m.jnt_dofadr[joints];qadr=m.jnt_qposadr[joints]
    speeds=np.array([speed_map[i] for i in jdof],np.float32);roots=m.body_rootid[m.jnt_bodyid[joints]]
    arms=[i for i in range(m.nu) if '/arm_' in m.actuator(i).name];arm_joints=m.actuator_trnid[arms,0];arm_dofs=m.jnt_dofadr[arm_joints]
    arm_map=np.array([[float(j==k) for k in arm_joints] for j in joints],np.float32)
    cfms=np.where(np.isin(m.body_rootid,[2,28]),.025,0.).astype(np.float32)
    params=np.c_[cfms,np.where(cfms>0,1.,1e32),np.zeros(54)].astype(np.float32)
    offset=np.full(118,.02,np.float32);offset[m.geom('payload_box').id]=1e-5
    lib,_=cpp.build(directory/'comparison-oracle');row_lib,_=row.build(directory/'row-oracle');patch_lib,_=patch.build(root/'tgs-contact')
    mat_lib,_=material_oracle(root/'materials')
    with np.load(directory/'material-inputs.npz') as a:coefficients=combine(mat_lib,a['properties'],a['modes'],pairs)
    _,_,controller_spec=functions('controller')
    cookies={};shadow_position=None;shadow_velocity=None
    report=dict(state='checking',passed=False,steps=[],task_success=False,tgs_task_runtime_verified=False,
        complete_physx_tgs_verified=False,strict_all_joint_speed_bounds_verified=False,
        native_report_sha256=digest(directory/'native.json'),audit_source_sha256=digest(__file__),outputs_sha256={},
        scope='Independent C mass/COM/control/wrench calculation and original C++ contact/joint impulse replay over all 8 continuously recorded states; shared native narrowphase witnesses, not SDK collision equivalence')
    path=directory/'validation.json';write_json(path,report)
    try:
        for entry in native['steps']:
            if entry['output_sha256']!=digest(directory/entry['file']):raise ValueError('Continuous native physical output changed')
            with np.load(directory/entry['file']) as a:s={k:a[k].copy() for k in a.files}
            # Independent double-precision spatial check of every dispatched pair,
            # using the actual device kinematics, separately from shared witnesses.
            rotations=s['geom_xmat'].astype(np.float64);positions=s['geom_xpos'].astype(np.float64)
            center=positions+np.einsum('bij,bj->bi',rotations,aabb[:,:3])
            extent=np.einsum('bij,bj->bi',abs(rotations),aabb[:,3:])
            first,second=driver_pairs.T
            margin=offset[first]+offset[second]+2e-4
            expected_pairs=np.all(abs(center[first]-center[second])-extent[first]-extent[second]<=margin[:,None],axis=1)
            normal=rotations[first,:,2]
            plane_gap=np.sum((center[second]-positions[first])*normal,axis=1)-np.sum(extent[second]*abs(normal),axis=1)
            expected_pairs=np.where(is_plane[first],plane_gap<=margin,expected_pairs)
            expected_groups=[];cursor=0
            for group in schema['groups']:
                expected_groups.append(np.any(expected_pairs[cursor:cursor+group['pair_count']]))
                cursor+=group['pair_count']
            np.testing.assert_array_equal(s['tgs_pair_flags'],expected_pairs.astype(np.uint32))
            np.testing.assert_array_equal(s['tgs_group_flags'],np.array(expected_groups,np.uint32))
            if shadow_position is None:shadow_position=s['before.qpos'].astype(np.float64);shadow_velocity=s['before.qvel'].astype(np.float64)
            np.testing.assert_allclose(shadow_position,s['before.qpos'],rtol=1e-4,atol=2e-5)
            np.testing.assert_allclose(shadow_velocity,s['before.qvel'],rtol=1e-4,atol=1e-3)
            control=controller_reference(controller_spec,shadow_position,shadow_velocity,s['upper'],s['lower'],s['leg_stiffness'],s['leg_damping'])
            np.testing.assert_allclose(s['ctrl'],control,rtol=1e-4,atol=1e-4)
            for root_id in np.unique(roots):
                selected=np.flatnonzero(roots==root_id)
                ratio=min(1.,float(np.min(speeds[selected]/np.maximum(abs(shadow_velocity[jdof[selected]]),1e-30))))
                shadow_velocity[jdof[selected]]*=ratio
            d.qpos[:]=shadow_position;d.qvel[:]=shadow_velocity;d.ctrl[:]=control;mujoco.mj_fwdPosition(m,d)
            expected_wrench=np.c_[np.einsum('bij,bj->bi',d.xmat.reshape(-1,3,3),s['local_wrench'][:,:3]),
                                  np.einsum('bij,bj->bi',d.xmat.reshape(-1,3,3),s['local_wrench'][:,3:])]
            d.xfrc_applied[:]=expected_wrench;mujoco.mj_forward(m,d)
            np.testing.assert_allclose(s['xfrc_applied'],expected_wrench,rtol=1e-4,atol=1e-4)
            mass=np.empty((54,54));mujoco.mj_fullM(m,mass,d.qM);np.testing.assert_allclose(s['qM'],mass,rtol=1e-4,atol=1e-4)
            np.testing.assert_allclose(s['frame.initial_smooth'],d.qfrc_smooth,rtol=1e-4,atol=1e-3)
            inv=np.linalg.inv(mass);jac=np.zeros((54,6,54),np.float64)
            for b in range(54):mujoco.mj_jacBodyCom(m,d,jac[b,:3],jac[b,3:],b)
            response=np.einsum('bin,nm,bjm->bij',jac,inv,jac);cfm=cfms*np.max(np.diagonal(response[:,:3,:3],axis1=1,axis2=2),axis=1)
            poses=np.empty((54,7),np.float32);poses[:,:3]=d.xipos
            for b in range(54):
                q=np.empty(4);mujoco.mju_mat2Quat(q,d.ximat[b]);poses[b,3:]=q[[1,2,3,0]]
            without=d.qfrc_smooth.copy();without[arm_dofs]-=d.qfrc_actuator[arm_dofs]
            velocity=shadow_velocity+.005*np.linalg.solve(mass,without)
            prepared=[]
            for identifier,slots in enumerate(groups):
                config=np.array([.005,.00125,1.,-.5,sum(offset[keys[identifier]]),0.,.04,.025],np.float32)
                if not np.any(s['contact.dist'][slots]<config[4]):continue
                c=np.zeros((4,13),np.float32);c[:,6]=1.;valid=np.zeros(4,np.float32);valid[:len(slots)]=1
                c[:len(slots),:3]=s['contact.pos'][slots];c[:len(slots),3:6]=s['contact.frame'][slots,0,:];c[:len(slots),6]=s['contact.dist'][slots];c[:,12]=1e32
                old,old_valid=cookies.get(identifier,(np.zeros((32,28),np.float32),np.zeros(32,np.float32)))
                material=np.r_[coefficients[slots[0]],4].astype(np.float32);b=bi[identifier]
                p=prepare_reference(patch_lib,row_lib,c,valid,poses[b],jac[b].astype(np.float32),response[b].astype(np.float32),cfm[b].astype(np.float32),
                    velocity.astype(np.float32),old,old_valid,material,params[b],config)
                if p[-1][0]:raise AssertionError('Independent patch overflow')
                if p[-1][1]:prepared.append(dict(id=identifier,p=p,normal=np.zeros((4,4),np.float32),friction=np.zeros((4,2,2),np.float32)))
            np.testing.assert_array_equal(s['prepared_manager_ids'],[p['id'] for p in prepared])
            act_for_joint=[int(np.flatnonzero(m.actuator_trnid[:,0]==j)[0]) for j in joints]
            drive_values=np.c_[arm_map@m.actuator_gainprm[arms,0],arm_map@(-m.actuator_biasprm[arms,2]),np.full(36,.00125),np.full(36,.005),
                np.diag(inv)[jdof],control[act_for_joint]-shadow_position[qadr],np.zeros(36)].astype(np.float32)
            descriptor=cpp.drive(lib,drive_values);cap=(arm_map@np.full(12,9.8))*.005
            child=m.jnt_bodyid[joints];parent=m.body_parentid[child];reciprocal=1/(np.diag(inv)[jdof]+np.maximum(cfm[child],cfm[parent]))
            error_low=shadow_position[qadr]-m.jnt_range[joints,0];error_high=m.jnt_range[joints,1]-shadow_position[qadr]
            motion=np.zeros(54,np.float64);drive=np.zeros(36,np.float32);low=drive.copy();high=drive.copy();body_impulse=np.zeros((54,6),np.float64)
            for sub in range(4):
                for item in prepared:
                    p=item['p'];settings=p[11].copy();settings[:,2]=sub*.00125
                    body_motion=np.einsum('bin,n->bi',p[10],motion)
                    out=cpp.manager(lib,velocity,mass,p[10],*p[:7],item['normal'],item['friction'],body_motion,settings)
                    velocity=out[0];item.update(normal=out[1],friction=out[2],broken=out[3]);body_impulse[bi[item['id']]]+=out[5]
                out=cpp.joint(lib,m,velocity,inv,descriptor,cap,speeds,error_low,error_high,reciprocal,motion[jdof],drive,low,high,
                    np.array([.00125,1.,sub*.00125,0.],np.float32))
                velocity,drive,low,high=out[:4];velocity=velocity.astype(np.float64)
                mujoco.mj_integratePos(m,shadow_position,velocity,.00125);motion+=velocity*.00125
            cookies={}
            for item in prepared:
                p=item['p'];cookie=p[7].copy();cookie[:,0]=p[9]@item['broken'];cookies[item['id']]=(cookie,p[8])
            np.testing.assert_allclose(s['qpos'],shadow_position,rtol=1e-4,atol=2e-5)
            np.testing.assert_allclose(s['qvel'],velocity,rtol=1e-4,atol=1e-3)
            np.testing.assert_allclose(s['contact_body_force'],body_impulse[:,:3]/.005,rtol=1e-3,atol=1e-3)
            actual_impulse=s['frame.contact_impulse']+s['frame.joint_impulse']
            residual=s['qM'].astype(np.float64)@(s['qvel']-s['frame.initial_velocity'])-.005*s['frame.without']-actual_impulse
            balance=float(np.linalg.norm(residual)/max(1.,np.linalg.norm(actual_impulse),np.linalg.norm(.005*s['frame.without'])))
            if balance>=1e-4:raise AssertionError('Actual continuous native step violates total impulse accounting')
            entry=dict(step=entry['index'],passed=True,managers=len(prepared),position_error=float(abs(s['qpos']-shadow_position).max()),
                broadphase_pairs_checked=len(driver_pairs),broadphase_groups_checked=len(expected_groups),
                velocity_error=float(abs(s['qvel']-velocity).max()),relative_momentum_residual=balance,
                contact_force_error=float(abs(s['contact_body_force']-body_impulse[:,:3]/.005).max()))
            report['steps'].append(entry);write_json(path,report);print('INDEPENDENT_CONTINUOUS_TGS_STEP',entry,flush=True)
            report['outputs_sha256'][native['steps'][entry['step']]['file']]=digest(directory/native['steps'][entry['step']]['file'])
            shadow_velocity=velocity
        report.update(state='checked',passed=True,continuous_native_original_scene_physics_verified=True)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc());raise
    finally:write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['record','compare']);args=parser.parse_args()
    record() if args.mode=='record' else compare()
