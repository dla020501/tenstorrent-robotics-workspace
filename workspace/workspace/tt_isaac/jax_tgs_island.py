"""Coupled generalized impulses for the complete original 54-DoF scene.

Contact rows use the already verified original PhysX TGS equations. A whole
shape-pair manager is solved locally before its accumulated spatial impulse is
propagated to ALL generalized velocities. This retains self-articulation cross
coupling without adding cross terms to the source's row-preparation response.
This is a new solver path; full SDK articulation ordering is not claimed.
"""
import numpy as np
import jax.numpy as jp

from . import jax_tgs_rows as rows
from .jax_linalg import triangular_solve


def inverse_from_factor(upper):
    identity=jp.eye(upper.shape[0],dtype=jp.float32)
    first=triangular_solve(upper,identity,left_side=True,lower=False,transpose_a=True,conjugate_a=False,unit_diagonal=False)
    return triangular_solve(upper,first,left_side=True,lower=False,transpose_a=False,conjugate_a=False,unit_diagonal=False)


def manager_step(qvel,inverse_mass,jacobian,normal_rows,normals,normal_valid,
                 friction_rows,friction_valid,coefficients,min_normal,
                 normal_impulses,friction_impulses,motion,settings):
    """One complete shape-pair manager in source patch/contact/anchor order.

    Four active patches suffice for this scene's four contacts. The separate
    persistent cache retains all 32 source slots. normal_rows[4,4,25],
    friction_rows[4,2,2,26], jacobian[2,6,54], settings[4,3] are explicit inputs.
    Buffer impulses persist across solver iterations within one physical frame.
    """
    velocity=jp.einsum('bin,n->bi',jacobian,qvel)
    impulse=jp.zeros((2,6),jp.float32)
    new_normal=[];new_friction=[];new_broken=[]
    for patch in range(4):
        normal_forces=[]
        for point in range(4):
            r=normal_rows[patch:patch+1,point:point+1,:].reshape(1,25)
            n=normals[patch:patch+1,point:point+1,:].reshape(1,3)
            old=normal_impulses[patch:patch+1,point:point+1].reshape(1)
            valid=normal_valid[patch:patch+1,point:point+1].reshape(())
            proposed,applied,change=rows.normal_step(r,n,velocity[None,:,:],motion[None,:,:],old,settings[patch:patch+1,:])
            velocity=jp.where(valid>0,proposed[0,:,:],velocity)
            change=change[0]*valid
            a=jp.concatenate((n[0,:],r[0,:3]))
            b=-jp.concatenate((n[0,:],r[0,4:7]))
            impulse=impulse+jp.stack((a,b),axis=0)*change
            normal_forces.append(jp.where(valid>0,applied[0],old[0]))
        normal_forces=jp.stack(normal_forces);new_normal.append(normal_forces)
        normal_force=jp.maximum(jp.sum(normal_forces*normal_valid[patch,:]),min_normal[patch])
        broken=jp.zeros((1,),jp.float32);friction_forces=[]
        for anchor in range(2):
            r=friction_rows[patch:patch+1,anchor:anchor+1,:,:].reshape(1,2,26)
            old=friction_impulses[patch:patch+1,anchor:anchor+1,:].reshape(1,2)
            valid=friction_valid[patch:patch+1,anchor:anchor+1].reshape(())
            coeff=jp.concatenate((normal_force.reshape(1),coefficients[patch,:])).reshape(1,3)
            v,applied,flag,change=rows.friction_step(r,velocity[None,:,:],motion[None,:,:],old,coeff,settings[patch:patch+1,2],broken)
            velocity=jp.where(valid>0,v[0,:,:],velocity)
            broken=jp.where(valid>0,flag,broken)
            change=change[0,:]*valid
            a=jp.concatenate((r[0,:,:3],r[0,:,3:6]),axis=1)
            b=-jp.concatenate((r[0,:,:3],r[0,:,6:9]),axis=1)
            impulse=impulse+jp.stack((jp.sum(a*change[:,None],axis=0),jp.sum(b*change[:,None],axis=0)))
            friction_forces.append(jp.where(valid>0,applied[0,:],old[0,:]))
        new_friction.append(jp.stack(friction_forces));new_broken.append(broken[0])
    generalized=jp.einsum('bin,bi->n',jacobian,impulse)
    return (qvel+inverse_mass@generalized,jp.stack(new_normal),jp.stack(new_friction),
            jp.stack(new_broken),generalized,impulse,velocity)


def force_drive(stiffness,damping,sub_dt,total_dt,unit_response,error,target_velocity):
    """Pinned computeImplicitDriveParamsForceDrive, TGS branch."""
    a=sub_dt*(sub_dt*stiffness+damping)
    b=sub_dt*damping*target_velocity
    x=jp.where(unit_response>0,1./(1.+a*unit_response),0.)
    initial=error-(total_dt-sub_dt)*target_velocity
    coefficient=stiffness*x*sub_dt
    return jp.stack((x*b+coefficient*initial,coefficient,-x*a,jp.ones_like(x),coefficient*target_velocity),axis=-1)


def drive_impulse(previous,velocity,delta_position,elapsed,descriptor):
    return previous*descriptor[...,3]+velocity*descriptor[...,2]+descriptor[...,0]-delta_position*descriptor[...,1]+elapsed*descriptor[...,4]


def limit_impulse(velocity,delta_position,previous_low,previous_high,unit,reciprocal,
                  error_low,error_high,sub_dt,erp,velocity_iteration):
    """Pinned computeLimitImpulse including speculative and unloading branches."""
    future=delta_position+velocity*sub_dt
    low=error_low+delta_position;high=error_high-delta_position
    low_active=(low<0)|(error_low+future<0)
    high_active=(high<0)|(error_high-future<0)
    low_velocity=jp.where(low<0,jp.where(velocity_iteration,velocity,-low/sub_dt*erp),-low/sub_dt)
    high_velocity=jp.where(high<0,jp.where(velocity_iteration,velocity,high/sub_dt*erp),high/sub_dt)
    low_change=jp.maximum(previous_low+(low_velocity-velocity)*reciprocal,0.)-previous_low
    high_change=jp.minimum(previous_high+(high_velocity-velocity)*reciprocal,0.)-previous_high
    unload_low=jp.maximum(-velocity*reciprocal,-previous_low)
    unload_high=jp.minimum(-velocity*reciprocal,-previous_high)
    change=jp.where(low_active,low_change,jp.where(high_active,high_change,jp.where(velocity>0,unload_low,unload_high)))
    use_low=low_active|((~high_active)&(velocity>0))
    return (change,previous_low+jp.where(use_low,change,0.),previous_high+jp.where(use_low,0.,change),velocity+change*unit)


def joint_function(model):
    # Complete original 36 hinge constraints, including the 24 explicitly
    # controlled legs (zero implicit-drive coefficients, real limits/speeds).
    if np.any(model.dof_frictionloss):raise ValueError('Port source joint-friction forces before using this model')
    joints=np.flatnonzero(np.asarray(model.jnt_type)==3)
    if len(joints)!=36 or not np.all(model.jnt_limited[joints]):raise ValueError('Expected the complete original 36 limited hinges')
    dofs=np.asarray(model.jnt_dofadr[joints],np.int32)
    def sweep(qvel,inverse_mass,descriptor,drive_cap,maximum_speed,error_low,error_high,
              reciprocal,delta_position,drive_previous,limit_low,limit_high,settings):
        drives=[];lows=[];highs=[];speed_impulses=[];generalized=jp.zeros_like(qvel)
        for i,dof in enumerate(dofs):
            v=qvel[dof:dof+1].reshape(())
            drive=drive_impulse(drive_previous[i],v,delta_position[i],settings[2],descriptor[i,:])
            drive=jp.where(settings[3]>0,drive_previous[i],drive)
            drive=jp.clip(drive,-drive_cap[i],drive_cap[i]);d_drive=drive-drive_previous[i]
            unit=inverse_mass[dof:dof+1,dof:dof+1].reshape(())
            v=v+d_drive*unit
            d_limit,lo,hi,v=limit_impulse(v,delta_position[i],limit_low[i],limit_high[i],unit,reciprocal[i],
                error_low[i],error_high[i],settings[0],settings[1],settings[3]>0)
            d_speed=jp.where(jp.abs(v)>maximum_speed[i],(jp.clip(v,-maximum_speed[i],maximum_speed[i])-v)*reciprocal[i],0.)
            impulse=d_drive+d_limit+d_speed
            qvel=qvel+inverse_mass[:,dof:dof+1].reshape(-1)*impulse
            generalized=generalized+jp.asarray(np.eye(model.nv,dtype=np.float32)[dof])*impulse
            drives.append(drive);lows.append(lo);highs.append(hi);speed_impulses.append(d_speed)
        return qvel,jp.stack(drives),jp.stack(lows),jp.stack(highs),generalized,jp.stack(speed_impulses)
    return sweep
