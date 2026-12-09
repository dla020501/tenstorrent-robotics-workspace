"""Native preparation joining persistent patches to coupled contact impulses.

Every manager retains the source's 32-slot cookie. Its at most four current
contacts/patches are compacted on device, preserving source traversal order.
"""
import numpy as np
import jax.numpy as jp

from . import jax_tgs_rows as rows
from . import jax_tgs_island as island
from .jax_friction_patches import function as patch_function,rotate,product

PREPARED=('normal_rows','normals','normal_valid','friction_rows','friction_valid','coefficients','min_normal',
          'cookie','cookie_valid','cookie_patch_map','jacobian','settings','control')


def select_body(values,body_ids):
    selector=(body_ids[:,None]==jp.arange(values.shape[0],dtype=jp.float32)[None,:]).astype(jp.float32)
    result=selector@values.reshape(values.shape[0],-1)
    return result.reshape((len(body_ids),)+values.shape[1:])


def inertia_function(model):
    jacobian=rows.body_jacobian_function(model)
    iq=np.asarray(model.body_iquat,np.float32)[:,[1,2,3,0]]
    def inertia(upper,cdof,subtree_com,xipos,xquat,cfm_scale):
        inverse=island.inverse_from_factor(upper)
        jac=jacobian(cdof,subtree_com,xipos)
        response,cfm=rows.body_response(jac,inverse,jp.ones_like(cfm_scale),cfm_scale)
        quaternion=product(jp.concatenate((xquat[:,1:],xquat[:,:1]),axis=1),jp.asarray(iq))
        return inverse,jac,response,cfm,jp.concatenate((xipos,quaternion),axis=1)
    return inertia


def prepare_function():
    patches=patch_function(4)
    lower4=jp.asarray(np.tril(np.ones((4,4),np.float32),-1))
    lower32=jp.asarray(np.tril(np.ones((32,32),np.float32),-1))
    def prepare(contact,contact_valid,poses,jacobian,response,body_cfm,qvel,previous,previous_valid,material,body_parameters,config):
        # contact[4,13] = point,normal,separation,rest,restitution,target,maxI.
        # material[4] = combined static,dynamic,restitution,flags.
        # config = totaldt,subdt,bias,bounce,contactOffset,rest,frictionOffset,correlation.
        valid=(contact_valid>0)&(contact[:,6]<config[4])
        ranks=lower4@valid.astype(jp.float32)
        compact=((ranks[:,None]==jp.arange(4,dtype=jp.float32)[None,:])&valid[:,None]).astype(jp.float32)
        c=compact.T@contact
        valid=jp.arange(4,dtype=jp.float32)<jp.sum(valid.astype(jp.float32))
        pcontacts=jp.concatenate((c[:,:7],jp.broadcast_to(material[:3],(4,3)),jp.broadcast_to(material[3:4],(4,1))),axis=1)
        psettings=jp.stack((config[7],config[6],config[5],jp.asarray(0.,jp.float32))).reshape(1,4)
        outputs=patches(pcontacts[None,:,:],valid.astype(jp.float32)[None,:],poses[None,:,:],previous[None,:,:],previous_valid[None,:],psettings)
        packed=outputs[0][0,:,:];active=outputs[2][0,:];membership=outputs[3][0,:]
        # Stable current-patch compaction. At most four patches can contain the
        # four current contacts; old uncorrelated cache slots remain in cookie.
        ranks=lower32@active
        selection=((ranks[:,None]==jp.arange(4,dtype=jp.float32)[None,:])&(active[:,None]>0)).astype(jp.float32)
        patch=selection.T@packed
        patch_active=jp.sum(selection,axis=0)>0
        bank_id=jp.sum(selection*jp.arange(32,dtype=jp.float32)[:,None],axis=0)

        first=pcontacts[0,:];ordinal=jp.asarray(0.,jp.float32);cp_id=[];starts=[]
        for i in range(4):
            current=pcontacts[i,:]
            same=jp.all(current[7:10]==first[7:10])&(jp.sum(current[3:6]*first[3:6])>=.999)
            start=valid[i]&((~same) if i else jp.asarray(True))
            if i:ordinal=ordinal+start.astype(jp.float32)
            first=jp.where(start,current,first);cp_id.append(ordinal);starts.append(start)
        cp_id=jp.stack(cp_id);starts=jp.stack(starts)
        member=(membership[None,:]==bank_id[:,None])&valid[None,:]&patch_active[:,None]
        head=(cp_id[None,:]==patch[:,40:41])&starts[None,:]&member
        normal=head.astype(jp.float32)@c[:,3:6]
        order=[]
        for i in range(4):
            earlier=(cp_id>cp_id[i])|((cp_id==cp_id[i])&(jp.arange(4)<i))
            rank=jp.sum((member&earlier[None,:]).astype(jp.float32),axis=1)
            order.append(((rank[:,None]==jp.arange(4,dtype=jp.float32)[None,:])&member[:,i:i+1]).astype(jp.float32))
        order=jp.stack(order,axis=1) # patch, source contact, destination slot
        nvalid=jp.sum(order,axis=1)
        ordered=jp.einsum('pso,sv->pov',order,c)
        normals=jp.broadcast_to(normal[:,None,:],(4,4,3))
        ordered=jp.concatenate((ordered[:,:,:3],normals,ordered[:,:,6:7],jp.full((4,4,1),config[5]),
            jp.full((4,4,1),material[2]),ordered[:,:,9:]),axis=2)
        velocity=jp.einsum('bin,n->bi',jacobian,qvel)
        pair_cfm=jp.max(body_cfm);slop=jp.max(body_parameters[:,2])
        normal_settings=jp.stack((config[0],config[1],config[2],config[3],pair_cfm,slop,jp.asarray(0.),jp.asarray(0.)))
        normal_rows=rows.normal_prepare(ordered.reshape(16,13),jp.broadcast_to(poses[:,:3],(16,2,3)),
            jp.broadcast_to(velocity,(16,2,6)),jp.broadcast_to(response,(16,2,6,6)),jp.broadcast_to(normal_settings,(16,8))).reshape(4,4,25)
        normal_rows=jp.where(nvalid[:,:,None]>0,normal_rows,0.)
        # Source initializes a quarter mean of estimated first normal impulses.
        minimum=.25*jp.sum(normal_rows[:,:,24]*nvalid,axis=1)/jp.maximum(jp.sum(nvalid,axis=1),1.)

        anchor_a=patch[:,12:18].reshape(4,2,3);anchor_b=patch[:,18:24].reshape(4,2,3)
        ra=rotate(poses[0,3:][None,None,:],anchor_a);rb=rotate(poses[1,3:][None,None,:],anchor_b)
        lever=jp.stack((ra,rb),axis=2).reshape(8,2,3)
        n=jp.broadcast_to(normal[:,None,:],(4,2,3)).reshape(8,3)
        # Inactive slots need a finite basis during masked tensor evaluation.
        active_anchor=(jp.arange(2)[None,:]<patch[:,2:3])&patch_active[:,None]
        n=jp.where(active_anchor.reshape(8,1),n,jp.asarray([0.,0.,1.])[None,:])
        flags=patch[:,1]
        improved=jp.floor(flags/4.)-2.*jp.floor(flags/8.)>0
        scale=jp.where(improved&(patch[:,2]==2),.5,1.)
        disable_strong=jp.floor(flags/2.)-2.*jp.floor(flags/4.)>0
        friction_disabled=(flags-2.*jp.floor(flags/2.))>0
        fvalid=active_anchor&(~friction_disabled[:,None])
        fsettings=jp.stack((jp.full(4,config[1]),jp.full(4,config[2]),jp.full(4,slop),jp.full(4,pair_cfm),
            disable_strong.astype(jp.float32),scale,jp.zeros(4),jp.zeros(4)),axis=1)
        # Target velocity is common to this task (zero); preserve the source's
        # first contact in the head run for correctness with explicit targets.
        target=head.astype(jp.float32)@c[:,9:12]
        frows=rows.friction_prepare(n,jp.broadcast_to(poses[:,:3],(8,2,3)),lever,jp.broadcast_to(velocity,(8,2,6)),
            jp.broadcast_to(response,(8,2,6,6)),jp.broadcast_to(target[:,None,:],(4,2,3)).reshape(8,3),
            jp.broadcast_to(fsettings[:,None,:],(4,2,8)).reshape(8,8)).reshape(4,2,2,26)
        frows=jp.where(fvalid[:,:,None,None],frows,0.)
        # minPen is unbounded for positional iterations; maxPenBias is negative.
        settings=jp.stack((jp.full(4,-jp.min(body_parameters[:,1])),jp.full(4,-1e30),jp.zeros(4)),axis=1)
        control=jp.stack((outputs[4][0,2],jp.any(patch_active).astype(jp.float32))).astype(jp.uint32)
        return (normal_rows,normals,nvalid,frows,fvalid.astype(jp.float32),patch[:,3:5],minimum,
                outputs[5][0,:,:],outputs[2][0,:],selection,jacobian,settings,control)
    return prepare


def manager_world(qvel,inverse_mass,jacobian,normal_rows,normals,normal_valid,friction_rows,friction_valid,coefficients,
                  min_normal,normal_impulses,friction_impulses,generalized_motion,settings,elapsed):
    motion=jp.einsum('bin,n->bi',jacobian,generalized_motion)
    settings=jp.concatenate((settings[:,:2],jp.full((4,1),elapsed.reshape(()))),axis=1)
    return island.manager_step(qvel,inverse_mass,jacobian,normal_rows,normals,normal_valid,friction_rows,friction_valid,
        coefficients,min_normal,normal_impulses,friction_impulses,motion,settings)


def writeback(cookie,patch_map,broken):
    # Source overwrites the patch's broken byte with THIS final pass's result.
    return jp.concatenate(((patch_map@broken)[:,None],cookie[:,1:]),axis=1)


def pack_contact(distance,position,frame,material,config):
    return jp.concatenate((position,frame[:,0,:],distance[:,None],jp.full((4,1),config[5]),jp.full((4,1),material[2]),
        jp.zeros((4,3),jp.float32),jp.full((4,1),1e32)),axis=1)


def accumulate_spatial(current,impulse,body_ids):
    selector=(body_ids[:,None]==jp.arange(current.shape[0],dtype=jp.float32)[None,:]).astype(jp.float32)
    return current+selector.T@impulse


def frame_functions(model):
    from mujoco.mjx._src import forward
    from .jax_implicit_drive import specification
    from .jax_velocity_limits import source_limits
    spec=specification(model)
    joints=np.flatnonzero(np.asarray(model.jnt_type)==3);dofs=np.asarray(model.jnt_dofadr[joints],np.int32)
    selector=np.eye(model.nv,dtype=np.float32)[dofs]
    positions=np.eye(model.nq,dtype=np.float32)[model.jnt_qposadr[joints]]
    actuators={int(j):i for i,j in enumerate(model.actuator_trnid[:,0])}
    ctrl_selector=np.eye(model.nu,dtype=np.float32)[[actuators[int(j)] for j in joints]]
    arms=np.zeros((36,12),np.float32)
    for i,j in enumerate(joints):
        if actuators[int(j)] in spec['actuators']:arms[i,list(spec['actuators']).index(actuators[int(j)])]=1
    speed_dofs,speed_values,_=source_limits(model);speed_by_dof=dict(zip(speed_dofs,speed_values))
    speeds=jp.asarray([speed_by_dof[int(i)] for i in dofs],jp.float32)
    child=np.asarray(model.jnt_bodyid[joints],np.int32);parent=np.asarray(model.body_parentid[child],np.int32)
    child_sel=jp.asarray(np.eye(model.nbody,dtype=np.float32)[child]);parent_sel=jp.asarray(np.eye(model.nbody,dtype=np.float32)[parent])
    limits=jp.asarray(model.jnt_range[joints],jp.float32)
    roots=np.asarray(model.body_rootid[model.jnt_bodyid[joints]])
    root_masks=[(roots==root).astype(np.float32) for root in np.unique(roots)]
    arm_selector=jp.asarray(spec['selector'])
    arm_position=jp.asarray(np.eye(model.nq,dtype=np.float32)[spec['positions']])
    arm_control=jp.asarray(np.eye(model.nu,dtype=np.float32)[spec['actuators']])
    def initial_velocity(qvel):
        joint_velocity=jp.asarray(selector)@qvel
        factor=jp.ones_like(qvel);ratios=[]
        for group in root_masks:
            ratio=jp.minimum(1.,jp.min(jp.where(jp.asarray(group)>0,speeds/jp.maximum(jp.abs(joint_velocity),1e-30),1.)))
            factor=factor+(jp.asarray(selector).T@jp.asarray(group))*(ratio-1.)
            ratios.append(ratio)
        return qvel*factor,jp.stack(ratios)
    def free(inverse_mass,smooth,qpos,qvel,ctrl,stiffness,damping,total_dt):
        error=arm_control@ctrl-arm_position@qpos
        current=jp.clip(stiffness*error-damping*(arm_selector.T@qvel),-jp.asarray(spec['maximum']),jp.asarray(spec['maximum']))
        without=smooth-arm_selector@current
        return qvel+total_dt.reshape(())*(inverse_mass@without),without
    def joint_prepare(inverse_mass,body_cfm,qpos,ctrl,stiffness,damping,config):
        unit=jp.sum((jp.asarray(selector)@inverse_mass)*jp.asarray(selector),axis=1)
        cfm=jp.maximum(child_sel@body_cfm,parent_sel@body_cfm)
        reciprocal=jp.where(unit>0,1./jp.where(unit>0,unit+cfm,1.),0.)
        position=jp.asarray(positions)@qpos;target=jp.asarray(ctrl_selector)@ctrl
        kp=jp.asarray(arms)@stiffness;kd=jp.asarray(arms)@damping
        descriptor=island.force_drive(kp,kd,config[1],config[0],unit,target-position,jp.zeros_like(unit))
        cap=(jp.asarray(arms)@jp.asarray(spec['maximum']))*config[0]
        return descriptor,cap,speeds,position-limits[:,0],limits[:,1]-position,reciprocal
    def joint_motion(generalized_motion):return jp.asarray(selector)@generalized_motion
    sub_dt=float(model.opt.timestep)/4
    joint_types=tuple(int(value) for value in model.jnt_type)
    if model.na:raise ValueError('Port nonempty actuator activation states before advancing them')
    def integrate(qpos,qvel,time,generalized_motion):
        position=forward._integrate_pos(joint_types,qpos,qvel,sub_dt)
        return position,time+sub_dt,generalized_motion+qvel*sub_dt
    def finalize(velocity,old_velocity,contact_impulse,joint_impulse,drive,body_impulse,total_dt):
        dt=total_dt.reshape(())
        motor=jp.asarray(selector).T@drive/dt
        constraint=(contact_impulse+joint_impulse)/dt-motor
        return (velocity-old_velocity)/dt,constraint,motor,body_impulse[:,:3]/dt
    return {'initial_velocity':initial_velocity,'free':free,'joint_prepare':joint_prepare,'joint_motion':joint_motion,'integrate':integrate,'finalize':finalize}
