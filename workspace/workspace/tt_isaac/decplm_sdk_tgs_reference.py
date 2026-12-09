"""Full original-scene numeric16/1 systems with resolved SDK settings.

The installed5.11 values feed pinned5.4.2 source equations as an explicit
candidate. Eight systems are separately initialized, not a continuous episode
or proof of whole-engine/Kit equivalence. Mass/gains/materials stay sampled.
"""
import ctypes
import os
from pathlib import Path
import traceback
import numpy as np

from .storage import DATA,ROOT,read_json,write_json,now
from .decplm_parameter_world import digest


def run():
    os.environ['JAX_PLATFORMS']='cpu'
    import jax
    import mujoco
    from . import decplm_sdk_parameters as settings
    from . import jax_sdk_rigid_velocity as rigid
    from . import physx_rigid_velocity_oracle as rigid_cpp
    from . import jax_tgs_manager as manager
    from . import jax_tgs_island as island
    from . import jax_tgs_broadphase as broadphase
    from . import jax_tgs_variable_frame as variable
    from . import physx_tgs_island_oracle as cpp
    from . import physx_tgs_row_oracle as rows
    from .decplm_tgs_island_reference import checked_reference,prepare_reference
    root=DATA/'decplm';previous=root/'tgs-island'
    previous_reference=checked_reference(previous)
    model_path=root/'interval-wrenches/connected/properties.mjb'
    model=mujoco.MjModel.from_binary_path(str(model_path))
    sdk_dir,sdk,parameters=settings.checked(model)
    directory=root/'tgs-sdk-profile';directory.mkdir(exist_ok=True)
    path=directory/'reference.json'
    if path.exists():raise FileExistsError('Preserve previous SDK-profile numeric evidence')
    report=dict(state='checking',passed=False,started_at=now(),scene_cases=[],rigid_cases=[],
        native_parameter_integration_verified=False,continuous_sdk_profile_verified=False,
        original_isaac_parameter_binding_verified=False,complete_physx_tgs_verified=False,task_success=False,
        sampled_mass_gains_materials_preserved=True,
        scope='Eight full original54DoF numeric16/1 systems with actual SDK200Hz offsets/body settings and pinned5.4.2 equations; no native, continuous task, original Kit or whole SDK equivalence')
    write_json(path,report)
    fixtures=[]
    try:
        frames={name:jax.jit(fn) for name,fn in manager.frame_functions(model).items()}
        prepare=jax.jit(manager.prepare_function());solve=jax.jit(island.manager_step)
        joint=island.joint_function(model) # Separate float32 ops: preserved CPU fusion diagnosis.
        advance=jax.jit(variable.advance_function(model));phase=jax.jit(variable.phase)
        payload=jax.jit(rigid.function(model));rigid_fn=jax.jit(rigid.unconstrained)
        rigid_lib,report['rigid_oracle']=rigid_cpp.build(directory/'rigid-oracle')
        lib,report['cpp_oracle']=cpp.build(directory/'cpp-oracle')
        row_lib,_=rows.build(directory/'row-oracle')
        patch_path=root/'tgs-contact/cpp-oracle/libpatch_oracle.so'
        patch_lib=ctypes.CDLL(str(patch_path));patch_lib.prepare_patch.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int]+[ctypes.c_void_p]*5
        patch_lib.prepare_patch.restype=None
        sources=[Path(__file__),Path(settings.__file__),Path(rigid.__file__),Path(rigid_cpp.__file__),
            Path(manager.__file__),Path(island.__file__),Path(broadphase.__file__),Path(variable.__file__),
            sdk_dir/'reference.json',sdk_dir/'parameters.npz',previous/'reference.json',model_path,
            root/'runtime/schema.json',root/'runtime/initial.npz',patch_path]
        sources.extend(previous/name for name in previous_reference['fixtures_sha256'])
        report['inputs_sha256']={str(p):digest(p) for p in sources}
        report['body_setting_scope']='Rigid damping/caps apply to payload; original robot dampings are zero; articulated root caps/recursive unconstrained dynamics remain unverified'
        robot_ids=[e['body'] for e in sdk['native_model_mapping']['body_mapping'] if e['body_name']!='payload']
        if np.any(parameters['linear_damping'][robot_ids]) or np.any(parameters['angular_damping'][robot_ids]):
            raise ValueError('Nonzero articulated-body damping needs source recursive dynamics')
        rng=np.random.default_rng(27185)
        velocities=rng.normal(size=(64,2,3)).astype(np.float32)*40
        gravity=rng.normal(size=(64,3)).astype(np.float32)*9.81
        branch=np.zeros((64,7),np.float32)
        for i in range(64):branch[i]=[(0,.005,.1,1)[i%4],(0,.1,20,400)[i//4%4],(0,.05,10,400)[i//16%4],
            (0,1)[i//2%2],(0,1,100,1e32)[i//2%4],(0,1,100,10000)[i//8%4],i%2]
        velocities[0]=0.;velocities[1]=1e-12
        branch[:2]=[.005,0.,.05,1.,1e32,1e32,1.]
        want=rigid_cpp.velocity(rigid_lib,velocities,gravity,branch)
        got=np.asarray(rigid_fn(velocities,gravity,branch))
        np.testing.assert_allclose(got,want,rtol=2e-6,atol=2e-6)
        no_gravity=rigid_cpp.velocity(rigid_lib,velocities,np.zeros_like(gravity),branch)
        if not np.any(abs(want-no_gravity)>1e-5):raise AssertionError('Gravity was not exercised by the branch grid')
        np.testing.assert_array_equal(want[branch[:,6]>0],no_gravity[branch[:,6]>0])
        np.savez(directory/'rigid-branches.npz',velocity=velocities,gravity=gravity,settings=branch,expected=want)
        fixtures.append('rigid-branches.npz')
        report['rigid_cases']=[dict(count=64,passed=True,maximum_error=float(abs(got-want).max()),
            scope='Pinned source gravity/disabled gravity, damping saturation, zero/nonzero/max speed norm bounds')]
        params=settings.body_parameters(parameters);rigid_settings=settings.payload_settings(model,parameters)
        schema=read_json(root/'runtime/schema.json')
        with np.load(root/'runtime/initial.npz') as a:pairs=a[str(schema['names']['contact.geom'])].astype(np.int32)
        keys,inverse=np.unique(pairs,axis=0,return_inverse=True)
        groups=[np.flatnonzero(inverse==i) for i in range(len(keys))]
        offset=parameters['contact_offset'];rest=parameters['rest_offset']
        broad_fn,driver_pairs=broadphase.function(model,schema['groups'],pairs,offset);broad_fn=jax.jit(broad_fn)
        bounds=model.geom_aabb.copy();bounds[model.geom_type==0]=0
        starts=np.r_[0,np.cumsum([g['pair_count'] for g in schema['groups']])[:-1]]
        counts=np.max(parameters['actor_requests'],axis=0).astype(np.float32)
        body=model.body('payload').id;free_joint=int(model.body_jntadr[body]);dof=int(model.jnt_dofadr[free_joint])
        dynamics=mujoco.MjData(model)
        for entry in previous_reference['scene_cases']:
            case=entry['case']
            with np.load(previous/f'frame-{case}.npz') as a:f={k:a[k].copy() for k in a.files}
            dynamics.qpos[:]=f['qpos'];mujoco.mj_fwdPosition(model,dynamics)
            c_jac=np.zeros((6,54));mujoco.mj_jacBodyCom(model,dynamics,c_jac[:3],c_jac[3:],body)
            actual=[np.asarray(v) for v in payload(f['free_velocity'],f['jacobian'],f['upper'],rigid_settings)]
            world=(c_jac@f['free_velocity']).reshape(1,2,3).astype(np.float32)
            changed=rigid_cpp.velocity(rigid_lib,world,np.zeros((1,3),np.float32),rigid_settings.reshape(1,7))
            change=np.zeros(54,np.float64)
            if not np.array_equal(changed,world):
                change[dof:dof+6]=np.linalg.solve(c_jac[:,dof:dof+6],changed.reshape(6))-f['free_velocity'][dof:dof+6]
            np.testing.assert_allclose(actual[0],f['free_velocity']+change,rtol=2e-6,atol=2e-6)
            np.testing.assert_allclose(actual[2],f['mass']@change,rtol=2e-6,atol=2e-6)
            np.testing.assert_array_equal(actual[0][dof+6:],f['free_velocity'][dof+6:])
            qvel=actual[0];initial_sdk_velocity=qvel.copy();rigid_impulse=actual[2]
            flags=[np.asarray(v) for v in broad_fn(f['geom_xpos'],f['geom_xmat'])]
            center=f['geom_xpos'].astype(np.float64)+np.einsum('bij,bj->bi',f['geom_xmat'].astype(np.float64),bounds[:,:3])
            extent=np.einsum('bij,bj->bi',abs(f['geom_xmat'].astype(np.float64)),bounds[:,3:])
            a,b=driver_pairs.T;margin=offset[a]+offset[b]+2e-4
            expected_flags=np.all(abs(center[a]-center[b])-extent[a]-extent[b]<=margin[:,None],axis=1)
            normal=f['geom_xmat'][a,:,2]
            plane_gap=np.sum((center[b]-f['geom_xpos'][a])*normal,axis=1)-np.sum(extent[b]*abs(normal),axis=1)
            expected_flags=np.where(model.geom_type[a]==0,plane_gap<=margin,expected_flags)
            np.testing.assert_array_equal(flags[0],expected_flags)
            np.testing.assert_array_equal(flags[1],np.add.reduceat(expected_flags.astype(int),starts)>0)
            config=np.array([.005,.005/counts[0],2/np.sqrt(counts[0]),-sdk['resolved_scene']['bounce_threshold'],
                0.,0.,sdk['resolved_scene']['friction_offset'],sdk['resolved_scene']['friction_correlation']],np.float32)
            prepared=[]
            for item in entry['managers']:
                with np.load(previous/item['file']) as a:args=[a['input.'+str(i)].copy() for i in range(12)];ids=a['body_ids'].astype(np.int32)
                pair=keys[item['id']];args[11]=config.copy();args[11][4]=sum(offset[pair]);args[11][5]=sum(rest[pair])
                if not np.any((args[0][:,6]<args[11][4])&(args[1]>0)):continue
                args[6]=qvel;args[10]=params[ids]
                actual_prepared=[np.asarray(v) for v in prepare(*args)]
                expected=prepare_reference(patch_lib,row_lib,*args)
                for name,x,y in zip(manager.PREPARED,actual_prepared,expected):
                    np.testing.assert_allclose(x,y,rtol=3e-5,atol=3e-5,err_msg=f'SDK prep {case}/{item["id"]}/{name}')
                prepared.append(dict(id=item['id'],actual=actual_prepared,normal=np.zeros((4,4),np.float32),friction=np.zeros((4,2,2),np.float32)))
            if not prepared:raise ValueError('Full source scene unexpectedly has no contact')
            with np.load(root/f'interval-wrenches/connected/step-{case}.npz') as a:dist=a['contact.dist']
            required={i for i,slots in enumerate(groups) if np.any(dist[slots]<sum(offset[keys[i]]))}
            if required!={p['id'] for p in prepared}:raise ValueError('Original new-offset manager coverage is incomplete')
            joint_values=[np.asarray(v) for v in frames['joint_prepare'](f['inverse'],f['cfm'],f['qpos'],f['ctrl'],f['stiffness'],f['damping'],config)]
            qpos=f['qpos'].copy();clock=np.array(0.,np.float32);motion=np.zeros(54,np.float32)
            drive=np.zeros(36,np.float32);low=drive.copy();high=drive.copy();impulse=np.zeros(54,np.float64)
            max_manager_error=0.;before_final=None
            for iteration in range(int(counts.sum())):
                p={k:np.asarray(v) for k,v in phase(counts,np.array(.005,np.float32),np.array(iteration,np.float32)).items()}
                if p['velocity']:before_final=(qpos.copy(),clock.copy(),motion.copy(),drive.copy(),qvel.copy())
                for item in prepared:
                    a=item['actual'];contact_settings=a[11].copy();contact_settings[:,1]=p['normal_min_penetration'];contact_settings[:,2]=p['elapsed']
                    body_motion=np.einsum('bin,n->bi',a[10],motion)
                    args=[qvel,f['inverse'],a[10],*a[:7],item['normal'],item['friction'],body_motion,contact_settings]
                    actual=[np.asarray(v) for v in solve(*args)]
                    expected=cpp.manager(lib,qvel,f['mass'],a[10],*a[:7],item['normal'],item['friction'],body_motion,contact_settings)
                    for i,(x,y) in enumerate(zip(actual,expected)):np.testing.assert_allclose(x,y,rtol=5e-5,atol=5e-5,err_msg=f'SDK manager {case}/{iteration}/{i}')
                    max_manager_error=max(max_manager_error,float(abs(actual[0]-expected[0]).max()))
                    qvel=actual[0];item.update(normal=actual[1],friction=actual[2]);impulse+=actual[4]
                args=[qvel,f['inverse'],*joint_values,np.asarray(frames['joint_motion'](motion)),drive,low,high,p['joint_settings']]
                actual=[np.asarray(v) for v in joint(*args)];expected=cpp.joint(lib,model,*args)
                for i,(x,y) in enumerate(zip(actual,expected)):np.testing.assert_allclose(x,y,rtol=5e-5,atol=5e-5,err_msg=f'SDK joint {case}/{iteration}/{i}')
                impulse+=actual[4];qvel,drive,low,high=actual[:4]
                expected_position=qpos.astype(np.float64).copy();mujoco.mj_integratePos(model,expected_position,qvel.astype(np.float64),float(p['advance_dt']))
                qpos,clock,motion=[np.asarray(v) for v in advance(qpos,qvel,clock,motion,p['advance_dt'])]
                np.testing.assert_allclose(qpos,expected_position,rtol=2e-6,atol=2e-6)
                if p['velocity']:
                    for x,y in zip((qpos,clock,motion,drive),before_final[:4]):np.testing.assert_array_equal(x,y)
            np.testing.assert_allclose(clock,.005,rtol=0,atol=2e-9)
            total=impulse+rigid_impulse
            balance=float(np.linalg.norm(f['mass']@(qvel-f['scaled_velocity'])-.005*f['without']-total)/max(1.,np.linalg.norm(total)))
            if balance>=1e-4:raise AssertionError('Full SDK-profile frame impulse balance failed')
            name=f'frame-{case}.npz'
            np.savez(directory/name,qpos=qpos,qvel=qvel,time=clock,motion=motion,drive=drive,impulse=impulse,
                rigid_impulse=rigid_impulse,free_velocity=initial_sdk_velocity,before_rigid_velocity=f['free_velocity'],
                body_parameters=params,contact_offset=offset,rigid_settings=rigid_settings)
            fixtures.append(name)
            report['scene_cases'].append(dict(case=case,passed=True,full_scene_dofs=54,managers=len(prepared),
                position_iterations=16,velocity_iterations=1,broadphase_pairs_checked=len(driver_pairs),
                broadphase_groups_checked=len(schema['groups']),max_same_input_manager_velocity_error=max_manager_error,
                whole_frame_impulse_relative_residual=balance,rigid_impulse_norm=float(np.linalg.norm(rigid_impulse)),
                final_velocity_change=float(abs(qvel-before_final[4]).max()),final_velocity_pose_clock_motion_drive_unchanged=True))
            write_json(path,report);print('FULL_ORIGINAL_SDK_SETTINGS_FRAME',report['scene_cases'][-1],flush=True)
        with np.load(previous/'frame-0.npz') as a:f={k:a[k].copy() for k in a.files}
        specs={'rigid_payload':(payload,[f['free_velocity'],f['jacobian'],f['upper'],rigid_settings]),
            'rigid_branches':(rigid_fn,[velocities,gravity,branch]),'broadphase':(broad_fn,[f['geom_xpos'],f['geom_xmat']])}
        for name,(fn,args) in specs.items():
            hlo=str(fn.lower(*args).compiler_ir(dialect='stablehlo'))
            if 'stablehlo.gather' in hlo:raise ValueError('Unsupported gather in SDK profile '+name)
            (directory/(name+'.stablehlo.mlir')).write_text(hlo)
        report.update(state='checked',passed=True,cpu_full_sdk_parameter_systems_verified=True,
            fixtures_sha256={name:digest(directory/name) for name in fixtures})
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc());raise
    finally:write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':
    r=run();print(dict(passed=r['passed'],full_scene_systems=len(r['scene_cases'])))
