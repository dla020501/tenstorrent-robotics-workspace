"""Coupled contact, bounded implicit-drive, and joint-speed Newton kernels.

Experimental until full-model CPU/native/connected validation. The contact
potential remains MJX elliptic; this is not a PhysX TGS equivalence claim.
"""
import numpy as np

POLICY='coupled-contact-implicit-drive-speed-v1'


def functions(model,state,spec,dofs,limits):
    import jax
    import jax.numpy as jp
    from types import SimpleNamespace
    from .jax_newton import cone_terms,objective_change
    from .jax_contact_solver import elliptic_hessian
    from . import jax_implicit_drive as drive
    selector=jp.asarray(np.eye(model.nv,dtype='float32')[:,dofs])
    limits=jp.asarray(limits);index=jp.asarray(dofs);dt=spec['dt']
    def prepare(mass,smooth_force,qpos,qvel,ctrl):
        without,intercept=drive.inputs(spec,qpos,qvel,ctrl,smooth_force)
        free=jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(mass),without)
        return without,intercept,free
    def data_for(mass,without,free,friction,jac,weight,target):
        return state.replace(qM=mass,qfrc_smooth=without,qacc_smooth=free,
                 contact=state.contact.replace(friction=friction),efc_J=jac,efc_D=weight,efc_aref=target)
    def proposal(acc,mass,without,free,intercept,friction,jac,weight,target,velocity):
        data=data_for(mass,without,free,friction,jac,weight,target)
        _,force,active,h=cone_terms(model,data,acc)
        _,motor,diagonal=drive.terms(spec,intercept,acc)
        gradient=mass@acc-without-motor-jac.T@force
        hessian=elliptic_hessian(model,data,SimpleNamespace(active=active,h=h))
        hessian=hessian+diagonal[:,None]*jp.eye(model.nv)
        factor=jax.scipy.linalg.cho_factor(hessian)
        trial=acc-jax.scipy.linalg.cho_solve(factor,gradient)
        return velocity+dt*trial,hessian
    def line(acc,projected_velocity,mass,without,free,intercept,friction,jac,weight,target,velocity):
        data=data_for(mass,without,free,friction,jac,weight,target)
        endpoint=(projected_velocity-velocity)/dt
        direction=endpoint-acc
        alphas=jp.concatenate((.5**jp.arange(model.opt.ls_iterations+1,dtype=jp.float32),jp.zeros(1)))
        candidates=acc[None,:]+alphas[:,None]*direction[None,:]
        def change(candidate):
            step=candidate-acc
            # Correct the legacy smooth-acceleration energy to use the exact
            # supplied smooth force, so its gradient is the force residual.
            smooth_error=mass@free-without
            return objective_change(model,data,acc,candidate)+step@smooth_error+drive.cost_change(spec,intercept,acc,candidate)
        changes=jax.vmap(change)(candidates)
        best=jp.argmin(changes);selected=jp.arange(len(alphas))==best
        result=jp.sum(jp.where(selected[:,None],candidates,0.),axis=0)
        _,contact_force,_,_=cone_terms(model,data,result)
        _,motor,_=drive.terms(spec,intercept,result)
        reaction=jac.T@contact_force
        inertial=mass@result
        gradient=inertial-without-motor-reaction
        new_velocity=velocity+dt*result
        gdof=gradient[index]
        at_upper=new_velocity[index]>=limits-5e-6
        at_lower=new_velocity[index]<=-limits+5e-6
        limit_force=selector@jp.where((at_upper&(gdof<0))|(at_lower&(gdof>0)),gdof,0.)
        residual=gradient-limit_force
        scale=jp.maximum(1.,jp.maximum(jp.linalg.norm(inertial),jp.maximum(jp.linalg.norm(without),
                       jp.maximum(jp.linalg.norm(motor),jp.maximum(jp.linalg.norm(reaction),jp.linalg.norm(limit_force))))))
        balance=jp.linalg.norm(residual)/scale
        excess=jp.max(jp.abs(new_velocity[index])-limits)
        done=(balance<1e-5)&(excess<5e-6)
        return result,contact_force,reaction+limit_force,motor,done.astype(jp.uint32),balance,new_velocity
    return {'prepare':prepare,'proposal':proposal,'line':line}


def advance_function(model,state,spec):
    import jax.numpy as jp
    from mujoco.mjx._src import forward
    mask=jp.asarray(np.asarray(spec['selector']).sum(axis=1))
    def advance(time,qpos,velocity,acceleration,old_actuator_force,constraint_force,motor_force):
        actuator=old_actuator_force*(1-mask)+motor_force
        updated=state.replace(time=time,qpos=qpos,qvel=velocity+spec['dt']*acceleration,
                              qacc=acceleration,qacc_warmstart=acceleration,
                              qfrc_actuator=actuator,qfrc_constraint=constraint_force)
        updated=forward._advance(model,updated,updated.act_dot,jp.zeros_like(velocity))
        return tuple(getattr(updated,name) for name in
                     ('time','qpos','qvel','qacc','qacc_warmstart','qfrc_actuator','qfrc_constraint'))
    return advance
