"""Full original scene contact/motor impulse sweeps against original C++.

These are independently initialized recorded scene systems. Their four internal
pose advances are checked, but they are not a new continuous task trajectory.
"""
import os
from pathlib import Path
import traceback

import numpy as np

from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest


def prepare_reference(patch_lib,row_lib,contact,valid,poses,jacobian,response,cfm,qvel,previous,previous_valid,material,body_parameters,config):
    from . import physx_friction_patches as patches
    from . import physx_patch_oracle as cpp_patch
    from . import physx_tgs_row_oracle as cpp_row
    active=(valid>0)&(contact[:,6]<config[4]);c=contact[active].copy()
    pcontact=np.c_[c[:,:7],np.tile(material[:3],(len(c),1)),np.full(len(c),material[3])].astype(np.float32)
    cookie=[patches.Patch(v.copy()) for v,ok in zip(previous,previous_valid) if ok]
    result=patches.prepare(pcontact,poses,cookie,correlation_distance=config[7],friction_offset=config[6],rest_distance=config[5])
    source=cpp_patch.prepare(patch_lib,pcontact,poses,cookie,correlation_distance=config[7],friction_offset=config[6],rest_distance=config[5])
    np.testing.assert_allclose(result.packed(),source['packed'],rtol=2e-6,atol=2e-6)
    np.testing.assert_array_equal(result.membership(len(c)),source['membership'])
    normal_rows=np.zeros((4,4,25),np.float32);normals=np.zeros((4,4,3),np.float32);normal_valid=np.zeros((4,4),np.float32)
    friction_rows=np.zeros((4,2,2,26),np.float32);friction_valid=np.zeros((4,2),np.float32)
    coefficients=np.zeros((4,2),np.float32);minimum=np.zeros(4,np.float32);patch_map=np.zeros((32,4),np.float32)
    new_cookie=np.zeros((32,28),np.float32);new_valid=np.zeros(32,np.float32)
    packed=source['packed'];new_cookie[:len(packed)]=packed[:,:28];new_valid[:len(packed)]=packed[:,31]>0
    velocity=np.einsum('bin,n->bi',jacobian,qvel).astype(np.float32);patch_slot=0
    for bank,p in enumerate(result.patches):
        if not result.counts[bank]:continue
        patch_map[bank,patch_slot]=1;head=result.heads[bank]
        n=pcontact[result.contacts[head]['start'],3:6];normals[patch_slot]=n
        ordered=[]
        while head!=patches.END:
            cp=result.contacts[head];ordered.extend(range(cp['start'],cp['start']+cp['count']));head=cp['next']
        inputs=c[ordered].copy();inputs[:,3:6]=n;inputs[:,7]=config[5];inputs[:,8]=material[2]
        settings=np.tile(np.array([config[0],config[1],config[2],config[3],max(cfm),max(body_parameters[:,2]),0,0],np.float32),(len(inputs),1))
        r=cpp_row.prepare(row_lib,inputs,np.tile(poses[:,:3],(len(inputs),1,1)),np.tile(velocity,(len(inputs),1,1)),
            np.tile(response,(len(inputs),1,1,1)),settings)
        normal_rows[patch_slot,:len(inputs)]=r;normal_valid[patch_slot,:len(inputs)]=1
        minimum[patch_slot]=np.mean(r[:,24])*.25
        coefficients[patch_slot]=p.values[3:5]
        target=c[result.contacts[result.heads[bank]]['start'],9:12]
        for anchor in range(p.count):
            if int(p.values[1])&1:continue
            lever=np.stack((patches.rotate(poses[0,3:],p.values[12+anchor*3:15+anchor*3]),
                            patches.rotate(poses[1,3:],p.values[18+anchor*3:21+anchor*3])))[None].astype(np.float32)
            scale=.5 if int(p.values[1])&4 and p.count==2 else 1.
            s=np.array([[config[1],config[2],max(body_parameters[:,2]),max(cfm),bool(int(p.values[1])&2),scale,0,0]],np.float32)
            friction_rows[patch_slot,anchor]=cpp_row.friction(row_lib,n[None],poses[None,:,:3],lever,velocity[None],response[None],target[None],s)[0]
            friction_valid[patch_slot,anchor]=1
        patch_slot+=1
    settings=np.tile(np.array([-min(body_parameters[:,1]),-1e30,0.],np.float32),(4,1))
    return (normal_rows,normals,normal_valid,friction_rows,friction_valid,coefficients,minimum,
        new_cookie,new_valid,patch_map,jacobian.copy(),settings,np.array([result.overflow,patch_slot>0],np.float32))


def checked_reference(directory=None):
    d=Path(directory or DATA/'decplm/tgs-island');r=read_json(d/'reference.json',{})
    if not (r.get('passed') and len(r.get('scene_cases',[]))==8 and r.get('full_scene_dofs')==54
            and r.get('four_substeps_verified') and r.get('whole_chain_impulse_balance_verified')):
        raise ValueError('Require complete original-scene coupled TGS impulse evidence')
    for p,sha in r['inputs_sha256'].items():
        if not Path(p).is_file() or digest(p)!=sha:raise ValueError('Coupled TGS input changed: '+p)
    sources={**r['cpp_oracle']['source_rows']['source_sha256'],**r['cpp_oracle']['joint_source_sha256']}
    for p,sha in sources.items():
        if not Path(p).is_file() or digest(p)!=sha:raise ValueError('Pinned coupled TGS source changed: '+p)
    for name,sha in r['fixtures_sha256'].items():
        if Path(name).name!=name or not (d/name).is_file() or digest(d/name)!=sha:raise ValueError('Coupled TGS fixture changed: '+name)
    return r


def checked_native_rows():
    """Require the actual preceding 52-call native chain, not CPU proof alone."""
    from . import decplm_tgs_row_native as native
    directory,_=native.checked();r=read_json(directory/'native.json',{})
    c=read_json(directory/'native-programs/contract.json',{})
    if not (r.get('passed') and r.get('native_original_scene_tgs_row_chain_verified')
            and r.get('full_scene_steps')==8 and len(r.get('cases',[]))==52
            and c.get('state')=='exported' and c.get('adapter_sha256')==digest(native.__file__)
            and c.get('reference_sha256')==digest(directory/'reference.json')
            and r.get('reference_sha256')==c['reference_sha256'] and len(c.get('programs',{}))==14):
        raise ValueError('Require actual complete native original-scene TGS row chain')
    for name,info in c['programs'].items():
        if digest(directory/f'native-programs/{name}/codegen/graph_0/main.py')!=info['graph_sha256']:
            raise ValueError('Preceding TGS row graph changed')
    for case in r['cases']:
        if not case.get('passed') or digest(directory/'native-outputs'/case['file'])!=case['output_sha256']:
            raise ValueError('Preceding TGS row execution evidence changed')
    return r


def reference():
    os.environ['JAX_PLATFORMS']='cpu'
    import jax
    import mujoco
    from . import jax_tgs_island as island
    from . import jax_tgs_manager as manager
    from . import physx_tgs_island_oracle as cpp
    from . import physx_tgs_row_oracle as cpp_row
    from . import physx_patch_oracle as cpp_patch
    from .decplm_tgs_row_native import checked as checked_rows
    from . import jax_tgs_broadphase as broadphase
    root=DATA/'decplm';directory=root/'tgs-island';directory.mkdir(exist_ok=True)
    checked_rows();checked_native_rows()
    report=dict(state='checking',passed=False,scene_cases=[],full_scene_dofs=54,task_success=False,
        native_execution_verified=False,tgs_task_runtime_verified=False,complete_physx_tgs_verified=False,
        original_isaac_parameter_binding_verified=False,
        strict_all_joint_speed_bounds_verified=False,
        scope='Eight full recorded original-scene contact/motor systems, each four coupled impulse sweeps and pose substeps; numeric systems, no continuous task trajectory or SDK recursive-order equivalence')
    path=directory/'reference.json';write_json(path,report)
    files=[Path(__file__),Path(island.__file__),Path(manager.__file__),Path(cpp.__file__),
        Path(__file__).with_name('jax_linalg.py'),Path(__file__).with_name('jax_tgs_rows.py'),Path(__file__).with_name('jax_friction_patches.py'),
        root/'tgs-rows/reference.json',root/'tgs-rows/native.json',root/'runtime/schema.json',root/'runtime/initial.npz',
        root/'materials/pairs-1.npz',root/'interval-wrenches/connected/properties.mjb',Path(broadphase.__file__)]
    files.extend(root/f'interval-wrenches/connected/step-{step}.npz' for step in range(8))
    report['inputs_sha256']={str(p):digest(p) for p in files};fixtures=[]
    try:
        lib,report['cpp_oracle']=cpp.build(directory/'cpp-oracle')
        row_lib,_=cpp_row.build(directory/'row-oracle');patch_lib,_=cpp_patch.build(root/'tgs-contact')
        m=mujoco.MjModel.from_binary_path(str(root/'interval-wrenches/connected/properties.mjb'));d=mujoco.MjData(m)
        schema=read_json(root/'runtime/schema.json')
        with np.load(root/'runtime/initial.npz') as a:pairs=a[str(schema['names']['contact.geom'])].astype(np.int32)
        with np.load(root/'materials/pairs-1.npz') as a:material_coefficients=a['full_reference'].copy()
        keys,inverse=np.unique(pairs,axis=0,return_inverse=True);groups=[np.where(inverse==i)[0] for i in range(len(keys))]
        bodies=m.geom_bodyid[keys][:,::-1]
        articulation=np.isin(m.body_rootid,[2,28])
        body_params=np.c_[np.where(articulation,.025,0.),np.where(articulation,1.,1e32),np.zeros(m.nbody)].astype(np.float32)
        # SDK defaults are explicit numeric inputs. Contact witness generation
        # and actual Kit/USD default binding are NOT certified by this fixture.
        contact_offset=np.full(m.ngeom,.02,np.float32);contact_offset[m.geom('payload_box').id]=1e-5
        broad_fn,driver_pairs=broadphase.function(m,schema['groups'],pairs,contact_offset);broad_fn=jax.jit(broad_fn)
        joints=np.flatnonzero(m.jnt_type==3);dofs=np.asarray(m.jnt_dofadr[joints]);qadr=np.asarray(m.jnt_qposadr[joints])
        arm_actuators=[i for i in range(m.nu) if '/arm_' in m.actuator(i).name]
        arm_joints=np.asarray(m.actuator_trnid[arm_actuators,0]);arm_dofs=m.jnt_dofadr[arm_joints];arm_qpos=m.jnt_qposadr[arm_joints]
        frames=manager.frame_functions(m)
        inertia=jax.jit(manager.inertia_function(m));prepare=jax.jit(manager.prepare_function())
        solve=jax.jit(island.manager_step);joints_fn=jax.jit(island.joint_function(m))
        frame={name:jax.jit(fn) for name,fn in frames.items()}
        report['manager_count']=len(keys);report['pair_slots']=len(pairs)
        for case in range(8):
            with np.load(root/f'interval-wrenches/connected/step-{case}.npz') as a:s={k:a[k].copy() for k in a.files}
            d.qpos[:]=s['before.qpos'];d.qvel[:]=s['before.qvel'];d.ctrl[:]=s['ctrl'];mujoco.mj_forward(m,d)
            mass=np.empty((54,54));mujoco.mj_fullM(m,mass,d.qM);upper=np.linalg.cholesky(mass).T.astype(np.float32)
            inv,jac,response,cfm,poses=[np.asarray(x) for x in inertia(upper,d.cdof.astype(np.float32),d.subtree_com.astype(np.float32),
                d.xipos.astype(np.float32),d.xquat.astype(np.float32),body_params[:,0])]
            residual=float(np.linalg.norm(mass@inv-np.eye(54))/np.sqrt(54))
            if residual>=1e-4:raise AssertionError('Full mass inverse violates independent C identity balance')
            np.testing.assert_allclose(inv,np.linalg.inv(mass),rtol=2e-4,atol=2e-4)
            expected_pose=np.empty_like(poses);expected_pose[:,:3]=d.xipos
            for i in range(m.nbody):
                q=np.empty(4);mujoco.mju_mat2Quat(q,d.ximat[i]);expected_pose[i,3:]=q[[1,2,3,0]]
            # Quaternion sign is immaterial; compare the rotation of three axes.
            from .physx_friction_patches import rotate
            for body in range(m.nbody):
                for axis in np.eye(3):np.testing.assert_allclose(rotate(poses[body,3:],axis),rotate(expected_pose[body,3:],axis),rtol=2e-6,atol=2e-6)
            # SDK biasCoefficient = 2*sqrt(1/positionIterations); contact prep
            # independently caps it at .8, while joint limits use the full value.
            kp=s['arm_stiffness'];kd=s['arm_damping'];config=np.array([.005,.00125,1.,-.5,0.,0.,.04,.025],np.float32)
            broad=[np.asarray(x) for x in broad_fn(d.geom_xpos.astype(np.float32),d.geom_xmat.reshape(-1,3,3).astype(np.float32))]
            bounds=m.geom_aabb.copy();bounds[m.geom_type==0]=0
            rotations=d.geom_xmat.reshape(-1,3,3)
            center=d.geom_xpos+np.einsum('nij,nj->ni',rotations,bounds[:,:3])
            extent=np.einsum('nij,nj->ni',abs(rotations),bounds[:,3:])
            a,b=driver_pairs.T;margin=contact_offset[a]+contact_offset[b]+2e-4
            possible=(abs(center[a]-center[b])-extent[a]-extent[b]<=margin[:,None]).all(1)
            plane_gap=np.sum((center[b]-d.geom_xpos[a])*rotations[a,:,2],axis=1)-np.sum(extent[b]*abs(rotations[a,:,2]),axis=1)
            possible=np.where(m.geom_type[a]==0,plane_gap<=margin,possible)
            starts=np.r_[0,np.cumsum([g['pair_count'] for g in schema['groups']])[:-1]]
            group_possible=np.add.reduceat(possible.astype(int),starts)>0
            np.testing.assert_array_equal(broad[0],possible);np.testing.assert_array_equal(broad[1],group_possible)
            qpos=s['before.qpos'].astype(np.float32);old_velocity=s['before.qvel'].astype(np.float32)
            scaled,scaling=[np.asarray(x) for x in frame['initial_velocity'](old_velocity)]
            # Existing source recordings already satisfy the old strict bound.
            # This source pre-FD operation must preserve those valid inputs.
            np.testing.assert_allclose(scaled,old_velocity,rtol=2e-6,atol=2e-6)
            qvel,without=[np.asarray(x) for x in frame['free'](inv,s['qfrc_smooth'],qpos,scaled,s['ctrl'],kp,kd,np.array(.005,np.float32))]
            arm_force=np.clip(kp*(s['ctrl'][arm_actuators]-qpos[arm_qpos])-kd*old_velocity[arm_dofs],-9.8,9.8)
            expected_without=s['qfrc_smooth'].astype(np.float64).copy();expected_without[arm_dofs]-=arm_force
            expected_velocity=scaled.astype(np.float64)+.005*np.linalg.solve(mass,expected_without)
            np.testing.assert_allclose(qvel,expected_velocity,rtol=2e-5,atol=2e-5)
            prepared=[];initial=dict(upper=upper,cdof=d.cdof.astype(np.float32),subtree_com=d.subtree_com.astype(np.float32),
                xipos=d.xipos.astype(np.float32),xquat=d.xquat.astype(np.float32),cfm_scale=body_params[:,0],qpos=qpos,old_velocity=old_velocity,
                smooth=s['qfrc_smooth'],ctrl=s['ctrl'],stiffness=kp,damping=kd,body_params=body_params,config=config,mass=mass,
                free_velocity=qvel,without=without,inverse=inv,jacobian=jac,response=response,cfm=cfm,poses=poses,
                scaled_velocity=scaled,scaling=scaling,geom_xpos=d.geom_xpos.astype(np.float32),geom_xmat=rotations.astype(np.float32),
                broadphase_pairs=broad[0],broadphase_groups=broad[1],contact_offset=contact_offset)
            np.savez(directory/f'frame-{case}.npz',**initial);fixtures.append(f'frame-{case}.npz')
            for index,slots in enumerate(groups):
                conf=config.copy();conf[4]=sum(contact_offset[keys[index]])
                if not np.any(s['contact.dist'][slots]<conf[4]):continue
                c=np.zeros((4,13),np.float32);c[:,6]=1.;valid=np.zeros(4,np.float32)
                c[:len(slots),:3]=s['contact.pos'][slots];c[:len(slots),3:6]=s['contact.frame'][slots,0,:]
                c[:len(slots),6]=s['contact.dist'][slots];c[:,12]=1e32;valid[:len(slots)]=1
                material=np.r_[material_coefficients[slots[0]],4].astype(np.float32);bi=bodies[index]
                args=[c,valid,poses[bi],jac[bi],response[bi],cfm[bi],qvel,np.zeros((32,28),np.float32),np.zeros(32,np.float32),material,body_params[bi],conf]
                actual=[np.asarray(x) for x in prepare(*args)]
                expected=prepare_reference(patch_lib,row_lib,*args)
                for name,a,b in zip(manager.PREPARED,actual,expected):
                    np.testing.assert_allclose(a,b,rtol=3e-5,atol=3e-5,err_msg=f'case{case}/manager{index}/{name}')
                    if name in {'normal_valid','friction_valid','cookie_valid','cookie_patch_map','control'}:np.testing.assert_array_equal(a,b)
                if expected[-1][0]:raise AssertionError('Source friction patch overflow')
                file=f'manager-{case}-{index}.npz';np.savez(directory/file,**{'input.'+str(i):v for i,v in enumerate(args)},
                    **{'output.'+str(i):v for i,v in enumerate(expected)},body_ids=bi.astype(np.float32))
                fixtures.append(file);prepared.append(dict(id=index,file=file,actual=actual,expected=expected,
                    normal=np.zeros((4,4),np.float32),friction=np.zeros((4,2,2),np.float32)))
            if not prepared:raise AssertionError('Original scene has no contact managers')
            joint_args=[inv,cfm,qpos,s['ctrl'],kp,kd,config]
            desc,cap,speeds,elow,ehigh,recip=[np.asarray(x) for x in frame['joint_prepare'](*joint_args)]
            unit=np.diag(inv)[dofs];arm_map=np.zeros((36,12),np.float32)
            for i,j in enumerate(joints):
                if j in arm_joints:arm_map[i,list(arm_joints).index(j)]=1
            errors=(s['ctrl'][[np.where(m.actuator_trnid[:,0]==j)[0][0] for j in joints]]-qpos[qadr])
            drive_values=np.c_[arm_map@kp,arm_map@kd,np.full(36,.00125),np.full(36,.005),unit,errors,np.zeros(36)].astype(np.float32)
            np.testing.assert_allclose(desc,cpp.drive(lib,drive_values),rtol=2e-6,atol=2e-6)
            motion=np.zeros(54,np.float32);drive=np.zeros(36,np.float32);low=drive.copy();high=drive.copy()
            impulse=np.zeros(54,np.float64);max_velocity_error=0.;max_position_error=0.;step_records=[]
            expected_position=qpos.astype(np.float64).copy()
            for substep in range(4):
                elapsed=np.float32(substep*.00125)
                for p in prepared:
                    a=p['actual'];e=p['expected'];settings=e[11].copy();settings[:,2]=elapsed
                    body_motion=np.einsum('bin,n->bi',a[10],motion)
                    arguments=[qvel,inv,a[10],a[0],a[1],a[2],a[3],a[4],a[5],a[6],p['normal'],p['friction'],body_motion,settings]
                    got=[np.asarray(x) for x in solve(*arguments)]
                    want=cpp.manager(lib,qvel,mass,e[10],e[0],e[1],e[2],e[3],e[4],e[5],e[6],p['normal'],p['friction'],body_motion,settings)
                    for i,(x,y) in enumerate(zip(got,want)):np.testing.assert_allclose(x,y,rtol=5e-5,atol=5e-5,err_msg=f'manager coupled output{i}')
                    np.testing.assert_array_equal(got[3],want[3])
                    momentum=mass@(got[0]-qvel)-got[4]
                    balance=float(np.linalg.norm(momentum)/max(1.,np.linalg.norm(got[4])))
                    if balance>=1e-4:raise AssertionError('Manager impulse violates whole-system momentum balance')
                    max_velocity_error=max(max_velocity_error,float(abs(got[0]-want[0]).max()))
                    qvel=got[0];p['normal']=got[1];p['friction']=got[2];impulse+=got[4]
                settings=np.array([.00125,config[2],elapsed,0.],np.float32)
                delta=np.asarray(frame['joint_motion'](motion))
                args=[qvel,inv,desc,cap,speeds,elow,ehigh,recip,delta,drive,low,high,settings]
                got=[np.asarray(x) for x in joints_fn(*args)];want=cpp.joint(lib,m,*args)
                for i,(x,y) in enumerate(zip(got,want)):np.testing.assert_allclose(x,y,rtol=5e-5,atol=5e-5,err_msg='whole joint sweep '+str(i))
                impulse+=got[4];qvel,drive,low,high=got[:4]
                if np.max(abs(drive)-cap)>1e-6:raise AssertionError('Source total-frame motor impulse cap exceeded')
                position,time,motion=[np.asarray(x) for x in frame['integrate'](qpos,qvel,np.array(substep*.00125,np.float32),motion)]
                expected_position=qpos.astype(np.float64).copy();mujoco.mj_integratePos(m,expected_position,qvel.astype(np.float64),.00125)
                np.testing.assert_allclose(position,expected_position,rtol=2e-6,atol=2e-6)
                max_position_error=max(max_position_error,float(abs(position-expected_position).max()));qpos=position
                step_records.append(dict(substep=substep,elapsed=float(time),max_speed_excess=float(np.max(abs(qvel[dofs])-speeds))))
            residual=mass@(qvel-old_velocity)-.005*without-impulse
            balance=float(np.linalg.norm(residual)/max(1.,np.linalg.norm(.005*without),np.linalg.norm(impulse)))
            if balance>=1e-4:raise AssertionError('Frame momentum does not account for coupled contact, motor and limit impulses')
            file=f'frame-{case}-reference.npz';np.savez(directory/file,qpos=qpos,qvel=qvel,motion=motion,drive=drive,low=low,high=high,
                impulse=impulse,without=without,**{'normal.'+str(p['id']):p['normal'] for p in prepared},
                **{'friction.'+str(p['id']):p['friction'] for p in prepared});fixtures.append(file)
            entry=dict(case=case,passed=True,managers=[dict(id=p['id'],file=p['file']) for p in prepared],
                inverse_mass_identity_residual=float(np.linalg.norm(mass@inv-np.eye(54))/np.sqrt(54)),
                whole_frame_momentum_relative_residual=balance,max_manager_velocity_error=max_velocity_error,
                max_integrated_position_error=max_position_error,substeps=step_records)
            report['scene_cases'].append(entry);write_json(path,report);print('FULL_ORIGINAL_COUPLED_TGS_ISLAND',entry,flush=True)
        report.update(state='checked',passed=True,four_substeps_verified=True,whole_chain_impulse_balance_verified=True,
            source_joint_limit_impulses_verified=True,
            fixtures_sha256={name:digest(directory/name) for name in fixtures})
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc());raise
    finally:write_json(path,{**report,'checked_at':now()})
    checked_reference(directory);return report


if __name__=='__main__':reference()
