"""Full original scene spatial responses and pinned TGS contact-row evidence."""
import os
from pathlib import Path
import traceback

import numpy as np

from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest


def checked_reference(directory=None):
    directory=Path(directory or DATA/'decplm/tgs-rows');r=read_json(directory/'reference.json',{})
    if not (r.get('passed') and len(r.get('full_scene',[]))==8 and r.get('pair_slots')==7757
            and r.get('normal_prepare_verified') and r.get('normal_iteration_verified') and r.get('friction_prepare_verified')
            and r.get('friction_iteration_verified') and r.get('scene_tensor_chain_verified')):
        raise ValueError('Require complete original-scene TGS row evidence')
    for name,sha in r['inputs_sha256'].items():
        if not Path(name).is_file() or digest(name)!=sha:raise ValueError('TGS row source/input changed: '+name)
    for name,sha in r['cpp_oracle']['source_sha256'].items():
        if not Path(name).is_file() or digest(name)!=sha:raise ValueError('Pinned TGS/SIMD header changed: '+name)
    for name,sha in r['fixtures_sha256'].items():
        if Path(name).name!=name or not (directory/name).is_file() or digest(directory/name)!=sha:
            raise ValueError('TGS row fixture changed: '+name)
    return r


def reference():
    os.environ['JAX_PLATFORMS']='cpu'
    import jax
    import mujoco
    from . import jax_tgs_rows as rows
    from . import physx_tgs_row_oracle as cpp
    from . import physx_friction_patches as patches
    from . import jax_tgs_scene_rows as scene
    from .decplm_patch_reference import checked_reference as checked_patches
    root=DATA/'decplm';directory=root/'tgs-rows';directory.mkdir(exist_ok=True)
    checked_patches()
    report=dict(state='checking',passed=False,full_scene=[],numeric_cases=[],
        native_execution_verified=False,tgs_task_runtime_verified=False,complete_physx_tgs_verified=False,
        original_isaac_parameter_binding_verified=False,task_success=False,
        scope='Full original scene COM Jacobians, whole-chain spatial responses and original SIMD TGS row prep/normal iteration; CPU only, no time integration or original SDK binding credit')
    path=directory/'reference.json';write_json(path,report)
    inputs=[Path(__file__),Path(rows.__file__),Path(cpp.__file__),Path(patches.__file__),
        Path(__file__).with_name('jax_friction_patches.py'),Path(__file__).with_name('jax_materials.py'),Path(scene.__file__),
        root/'tgs-contact/reference.json',root/'runtime/schema.json',root/'runtime/initial.npz',
        root/'materials/pairs-1.npz',root/'interval-wrenches/connected/properties.mjb',
        root/'interval-wrenches/connected/validation.json']
    inputs.extend(root/f'interval-wrenches/connected/step-{step}.npz' for step in range(8))
    report['inputs_sha256']={str(p):digest(p) for p in inputs};files=[]
    try:
        lib,report['cpp_oracle']=cpp.build(directory)
        m=mujoco.MjModel.from_binary_path(str(root/'interval-wrenches/connected/properties.mjb'));d=mujoco.MjData(m)
        if (m.nbody,m.nv,m.ngeom)!=(54,54,118):raise ValueError('Require complete original scene')
        schema=read_json(root/'runtime/schema.json')
        with np.load(root/'runtime/initial.npz') as a:pairs=a[str(schema['names']['contact.geom'])].astype(np.int32)
        with np.load(root/'materials/pairs-1.npz') as a:coefficients=a['full_reference'].copy()
        body=m.geom_bodyid[pairs][:,::-1]
        keys,inverse=np.unique(pairs,axis=0,return_inverse=True)
        group_slots=[np.where(inverse==i)[0] for i in range(len(keys))]
        manager_bodies=m.geom_bodyid[keys][:,::-1]
        articulation=np.isin(m.body_rootid,[m.body('robot0/base').id,m.body('robot1/base').id]).astype(np.float32)
        jac_fn=jax.jit(rows.body_jacobian_function(m));response_fn=jax.jit(rows.body_response)
        prepare_fn=jax.jit(rows.normal_prepare);step_fn=jax.jit(rows.normal_step);friction_fn=jax.jit(rows.friction_prepare)
        friction_step_fn=jax.jit(rows.friction_step)
        scene_response_fn=jax.jit(scene.body_response);scene_normal_fn=jax.jit(scene.normal_function(m,pairs))
        scene_friction_fn=jax.jit(scene.friction_prepare)
        report.update(pair_slots=len(pairs),bodies=m.nbody,dofs=m.nv,manager_count=len(keys),
            settings=dict(total_dt=.005,position_microsteps=4,sub_dt=.00125,bias_coefficient=.8,bounce_threshold=-.5,
                articulation_cfm_scale=.025,solver_offset_slop=0.,default_max_impulse=1e32,sdk_material_flags=4),
            parameter_scope='Explicit pinned SDK defaults and original task timestep/iterations for numeric fixtures; Isaac/Kit USD override binding remains unverified',
            spatial_basis='World COM linear/angular; payload represented as an equivalent free six-DoF spatial body',
            inverse_mass_scope='Independent C mass inverse supplied as CPU fixture; no native inverse or full integrator execution credit')
        cookies=[[] for _ in keys]
        for step in range(8):
            if step==4:cookies=[[] for _ in keys]
            with np.load(root/f'interval-wrenches/connected/step-{step}.npz') as a:s={k:a[k].copy() for k in a.files}
            d.qpos[:]=s['before.qpos'];d.qvel[:]=s['before.qvel'];d.ctrl[:]=s['ctrl'];mujoco.mj_forward(m,d)
            jac=np.asarray(jac_fn(d.cdof.astype(np.float32),d.subtree_com.astype(np.float32),d.xipos.astype(np.float32)))
            independent_jac=np.zeros_like(jac,dtype=np.float64)
            for i in range(m.nbody):mujoco.mj_jacBodyCom(m,d,independent_jac[i,:3],independent_jac[i,3:],i)
            np.testing.assert_allclose(jac,independent_jac,atol=2e-6,rtol=2e-6)
            mass=np.empty((m.nv,m.nv));mujoco.mj_fullM(m,mass,d.qM);inverse_mass=np.linalg.inv(mass)
            response,cfm=[np.asarray(x) for x in response_fn(jac,inverse_mass.astype(np.float32),articulation,np.full(m.nbody,.025,np.float32))]
            expected_response=np.einsum('bin,nm,bjm->bij',independent_jac,inverse_mass,independent_jac)
            np.testing.assert_allclose(response,expected_response,atol=2e-5,rtol=1e-4)
            # Force balance is the invariant even for ill-conditioned distal
            # angular responses. Verify every body's six independent impulses.
            solved=np.einsum('nm,bim->bni',inverse_mass.astype(np.float32),jac)
            residual=np.einsum('mn,bni->bmi',mass,solved)-np.transpose(independent_jac,(0,2,1))
            balance=float(np.max(np.linalg.norm(residual,axis=1)/np.maximum(np.linalg.norm(independent_jac,axis=2),1.)))
            if balance>=1e-4:raise AssertionError('Whole-chain impulse response violates independent force balance')
            velocity=np.einsum('bin,n->bi',jac,d.qvel.astype(np.float32))
            com=d.xipos[body].astype(np.float32);vel=velocity[body];spatial=response[body]
            contact=np.c_[s['contact.pos'],s['contact.frame'][:,0,:],s['contact.dist'],np.zeros(len(pairs)),
                          coefficients[:,2],np.zeros((len(pairs),3)),np.full(len(pairs),1e32)].astype(np.float32)
            settings=np.tile(np.array([.005,.00125,.8,-.5,0.,0.,0.,0.],np.float32),(len(pairs),1))
            settings[:,4]=np.max(cfm[body],axis=1)
            prepared=np.asarray(prepare_fn(contact,com,vel,spatial,settings));expected=cpp.prepare(lib,contact,com,vel,spatial,settings)
            np.testing.assert_allclose(prepared,expected,rtol=2e-5,atol=2e-5)
            chain_response,chain_cfm,chain_velocity=scene_response_fn(jac,inverse_mass.astype(np.float32),articulation,
                np.full(m.nbody,.025,np.float32),d.qvel.astype(np.float32))
            chain_row,chain_pair_velocity=scene_normal_fn(contact,d.xipos.astype(np.float32),chain_velocity,chain_response,chain_cfm,settings)
            np.testing.assert_allclose(chain_row,expected,rtol=2e-5,atol=2e-5)
            np.testing.assert_allclose(chain_pair_velocity,vel,rtol=2e-6,atol=2e-6)
            normal=contact[:,3:6];motion=np.zeros_like(vel);previous=np.zeros(len(pairs),np.float32)
            solve_settings=np.tile(np.array([-1.,-1e10,0.],np.float32),(len(pairs),1))
            # This fixture checks the original capped normal row. Joint/drive
            # and between-contact coupling are separate whole-solver requirements.
            got=[np.asarray(x) for x in step_fn(prepared,normal,vel,motion,previous,solve_settings)]
            wanted=cpp.step(lib,expected,normal,vel,motion,previous,solve_settings)
            for a,b in zip(got,wanted):np.testing.assert_allclose(a,b,rtol=3e-5,atol=3e-5)
            file=f'normal-{step}.npz';np.savez(directory/file,contact=contact,com=com,velocity=vel,response=spatial,settings=settings,
                prepared=expected,motion=motion,previous=previous,solve_settings=solve_settings,normal_velocity=wanted[0],
                normal_impulse=wanted[1],normal_change=wanted[2],body_jacobian=jac,body_response=response,body_cfm=cfm,
                inverse_mass=inverse_mass.astype(np.float32),cdof=d.cdof.astype(np.float32),subtree_com=d.subtree_com.astype(np.float32),xipos=d.xipos.astype(np.float32),
                qvel=d.qvel.astype(np.float32),body_velocity=velocity,articulation_mask=articulation)
            files.append(file)

            q=np.empty((m.nbody,4))
            for i in range(m.nbody):mujoco.mju_mat2Quat(q[i],d.ximat[i])
            poses=np.c_[d.xipos,q[:,[1,2,3,0]]].astype(np.float32)
            patch_contacts=np.c_[s['contact.pos'],s['contact.frame'][:,0,:],s['contact.dist'],coefficients,np.full(len(pairs),4)].astype(np.float32)
            anchor_normals=[];anchor_bodies=[];anchor_levers=[];anchor_scales=[];anchor_coefficients=[]
            for manager,slots in enumerate(group_slots):
                active=slots[patch_contacts[slots,6]<np.float32(1e-5)];bi=manager_bodies[manager]
                patch=patches.prepare(patch_contacts[active],poses[bi],cookies[manager]);cookies[manager]=patch.cookie()
                for j,p in enumerate(patch.patches):
                    if not patch.counts[j]:continue
                    source_slots=active[patch.membership(len(active))==j]
                    # Numeric row fixture only: normal updates above are isolated
                    # rows, not a sequentially coupled full-patch solve.
                    normal_impulse=max(float(np.sum(wanted[1][source_slots])),float(np.mean(expected[source_slots,24])*.25))
                    for anchor in range(p.count):
                        anchor_normals.append(patch.world_normals[j]);anchor_bodies.append(bi)
                        anchor_levers.append([patches.rotate(poses[bi[0],3:],p.values[12+3*anchor:15+3*anchor]),
                                              patches.rotate(poses[bi[1],3:],p.values[18+3*anchor:21+3*anchor])])
                        # PxMaterial's pinned SDK default is improved-patch
                        # friction (bit4), giving half scale with two anchors.
                        anchor_scales.append(.5 if int(p.values[1])&4 and p.count==2 else 1.)
                        anchor_coefficients.append([normal_impulse,p.values[3],p.values[4]])
            if not anchor_normals:raise AssertionError('Full-scene contact fixture has no actual anchors')
            normal=np.asarray(anchor_normals,np.float32);bi=np.asarray(anchor_bodies,np.int32);lever=np.asarray(anchor_levers,np.float32)
            targets=np.zeros_like(normal);friction_settings=np.tile(np.array([.00125,.8,0,0,0,1,0,0],np.float32),(len(normal),1))
            friction_settings[:,3]=np.max(cfm[bi],axis=1);friction_settings[:,5]=anchor_scales
            friction=np.asarray(friction_fn(normal,d.xipos[bi].astype(np.float32),lever,velocity[bi],response[bi],targets,friction_settings))
            expected_friction=cpp.friction(lib,normal,d.xipos[bi],lever,velocity[bi],response[bi],targets,friction_settings)
            np.testing.assert_allclose(friction,expected_friction,rtol=2e-5,atol=2e-5)
            chain_friction,chain_pair_velocity=scene_friction_fn(normal,d.xipos.astype(np.float32),lever,chain_velocity,
                chain_response,chain_cfm,bi.astype(np.float32),targets,friction_settings)
            np.testing.assert_allclose(chain_friction,expected_friction,rtol=2e-5,atol=2e-5)
            np.testing.assert_allclose(chain_pair_velocity,velocity[bi],rtol=2e-6,atol=2e-6)
            fric_motion=np.zeros_like(velocity[bi]);fric_previous=np.zeros((len(bi),2),np.float32)
            fric_coefficients=np.asarray(anchor_coefficients,np.float32);elapsed=np.zeros(len(bi),np.float32);broken=np.zeros(len(bi),np.float32)
            fric_got=[np.asarray(x) for x in friction_step_fn(friction,velocity[bi],fric_motion,fric_previous,fric_coefficients,elapsed,broken)]
            fric_want=cpp.friction_step(lib,expected_friction,velocity[bi],fric_motion,fric_previous,fric_coefficients,elapsed,broken)
            for a,b in zip(fric_got,fric_want):np.testing.assert_allclose(a,b,rtol=3e-5,atol=3e-5)
            np.testing.assert_array_equal(fric_got[2],fric_want[2])
            file=f'friction-{step}.npz';np.savez(directory/file,normal=normal,com=d.xipos[bi].astype(np.float32),lever=lever,
                velocity=velocity[bi],response=response[bi],target_velocity=targets,settings=friction_settings,prepared=expected_friction,
                motion=fric_motion,previous=fric_previous,coefficients=fric_coefficients,elapsed=elapsed,previous_broken=broken,
                friction_velocity=fric_want[0],friction_impulse=fric_want[1],friction_broken=fric_want[2],friction_change=fric_want[3],body_ids=bi)
            files.append(file)
            entry=dict(step=step,passed=True,normal_rows=len(pairs),friction_anchors=len(normal),friction_rows=2*len(normal),
                max_jacobian_error=float(abs(jac-independent_jac).max()),max_response_error=float(abs(response-expected_response).max()),
                relative_impulse_force_balance=balance,max_normal_prepare_error=float(abs(prepared-expected).max()),
                max_normal_iteration_errors=[float(abs(a-b).max()) for a,b in zip(got,wanted)],
                max_friction_prepare_error=float(abs(friction-expected_friction).max()),max_body_cfm=float(cfm.max()),
                max_friction_iteration_errors=[float(abs(a-b).max()) for a,b in zip(fric_got,fric_want)],
                broken_friction_pairs=int(np.sum(fric_want[2])))
            report['full_scene'].append(entry);write_json(path,report);print('FULL_ORIGINAL_TGS_ROWS',entry,flush=True)

        # Exercise branches absent from the authored zero-restitution task:
        # bounce, separated contacts, slop, zero response, kinematics, impulse
        # caps, nonzero motion/previous impulses and disable-strong scaling.
        rng=np.random.default_rng(833);n=64
        normal=rng.normal(size=(n,3));normal/=np.linalg.norm(normal,axis=1)[:,None]
        contact=np.c_[rng.normal(size=(n,3)),normal,rng.uniform(-.01,.02,n),np.zeros(n),rng.uniform(0,1,n),rng.normal(size=(n,3)),rng.uniform(0,5,n)].astype(np.float32)
        com=rng.normal(size=(n,2,3)).astype(np.float32);vel=rng.normal(size=(n,2,6)).astype(np.float32)
        factor=rng.normal(size=(n,2,6,6)).astype(np.float32);spatial=np.einsum('nbik,nbjk->nbij',factor,factor)
        settings=np.tile(np.array([.005,.00125,.4,-.5,.02,.02,0,0],np.float32),(n,1));settings[::3,6]=1;settings[::4,7]=1
        spatial[0]=0;contact[1,8]=0
        actual=np.asarray(prepare_fn(contact,com,vel,spatial,settings));expected=cpp.prepare(lib,contact,com,vel,spatial,settings)
        np.testing.assert_allclose(actual,expected,rtol=2e-5,atol=2e-5)
        motion=rng.normal(size=vel.shape).astype(np.float32)*.001;previous=rng.uniform(0,3,n).astype(np.float32)
        solve=np.tile(np.array([-1.,-.1,.00125],np.float32),(n,1))
        a=[np.asarray(x) for x in step_fn(actual,contact[:,3:6],vel,motion,previous,solve)]
        b=cpp.step(lib,expected,contact[:,3:6],vel,motion,previous,solve)
        for x,y in zip(a,b):np.testing.assert_allclose(x,y,rtol=3e-5,atol=3e-5)
        file='normal-branches.npz';np.savez(directory/file,contact=contact,com=com,velocity=vel,response=spatial,settings=settings,
            prepared=expected,motion=motion,previous=previous,solve_settings=solve,normal_velocity=b[0],normal_impulse=b[1],normal_change=b[2]);files.append(file)
        friction_settings=settings.copy();friction_settings[:,:]=[.00125,.4,.02,.02,0,.5,0,0]
        friction_settings[::2,4]=1;friction_settings[::3,6]=1;friction_settings[::4,7]=1
        targets=rng.normal(size=(n,3)).astype(np.float32);lever=rng.normal(size=(n,2,3)).astype(np.float32)
        a=np.asarray(friction_fn(contact[:,3:6],com,lever,vel,spatial,targets,friction_settings))
        b=cpp.friction(lib,contact[:,3:6],com,lever,vel,spatial,targets,friction_settings)
        np.testing.assert_allclose(a,b,rtol=2e-5,atol=2e-5)
        fric_previous=rng.uniform(-1,1,(n,2)).astype(np.float32)
        coefficients=np.c_[rng.uniform(0,4,n),np.full(n,.8),np.full(n,.4)].astype(np.float32)
        elapsed=np.full(n,.00125,np.float32);broken=np.zeros(n,np.float32);broken[::5]=1
        got=[np.asarray(x) for x in friction_step_fn(a,vel,motion,fric_previous,coefficients,elapsed,broken)]
        want=cpp.friction_step(lib,b,vel,motion,fric_previous,coefficients,elapsed,broken)
        for x,y in zip(got,want):np.testing.assert_allclose(x,y,rtol=3e-5,atol=3e-5)
        np.testing.assert_array_equal(got[2],want[2])
        file='friction-branches.npz';np.savez(directory/file,normal=contact[:,3:6],com=com,lever=lever,velocity=vel,response=spatial,
            target_velocity=targets,settings=friction_settings,prepared=b,motion=motion,previous=fric_previous,
            coefficients=coefficients,elapsed=elapsed,previous_broken=broken,friction_velocity=want[0],friction_impulse=want[1],
            friction_broken=want[2],friction_change=want[3]);files.append(file)
        report['numeric_cases'].append(dict(passed=True,normal_rows=n,friction_rows=2*n,authored_task_case=False))
        report.update(state='checked',passed=True,normal_prepare_verified=True,normal_iteration_verified=True,friction_prepare_verified=True,friction_iteration_verified=True,
                      scene_tensor_chain_verified=True,
                      fixtures_sha256={name:digest(directory/name) for name in files})
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc());raise
    finally:write_json(path,{**report,'checked_at':now()})
    checked_reference(directory);return report


if __name__=='__main__':reference()
