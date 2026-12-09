"""Pinned rigid damping/speed limits in the full original generalized state.

The existing full-model free-force stage supplies force/gravity-updated velocity.
This then maps payload COM velocities through the actual native body Jacobian,
applies source damping/caps and returns the generalized momentum adjustment.
Articulation recursive unconstrained dynamics and gyroscopic fidelity are separate.
"""
import numpy as np
import jax.numpy as jp


def unconstrained(velocity,gravity,settings):
    # settings: dt,linearDamping,angularDamping,accelScale,maxLinearSq,
    # maxAngularSq,disableGravity. velocity[N,2,3] is world COM linear/angular.
    linear=velocity[:,0,:]+jp.where(settings[:,6:7]>0,0.,gravity*settings[:,0:1]*settings[:,3:4])
    angular=velocity[:,1,:]
    linear=linear*jp.maximum(1.-settings[:,1:2]*settings[:,0:1],0.)
    angular=angular*jp.maximum(1.-settings[:,2:3]*settings[:,0:1],0.)
    def capped(value,maximum):
        square=jp.sum(value*value,axis=1,keepdims=True)
        active=square>maximum
        # Source C++ evaluates the division only in its active clamp branch.
        # Protect inactive tensor lanes as well: a huge cap / tiny velocity
        # could otherwise overflow even though its result is never selected.
        denominator=jp.where(active,square,1.)
        scale=jp.where(active,jp.sqrt(maximum/denominator),1.)
        return value*scale
    return jp.stack((capped(linear,settings[:,4:5]),capped(angular,settings[:,5:6])),axis=1)


def function(model):
    body=model.body('payload').id;joint=int(model.body_jntadr[body]);dof=int(model.jnt_dofadr[joint])
    if (model.nv,model.nq)!=(54,57) or model.jnt_type[joint]!=0:
        raise ValueError('Require the full original scene and payload free joint')
    select=jp.asarray(np.eye(model.nv,dtype=np.float32)[dof:dof+6])
    def payload(qvel,body_jacobian,mass_factor,settings):
        jac=body_jacobian[body:body+1,:,:].reshape(6,model.nv)
        before=(jac@qvel).reshape(1,2,3)
        after=unconstrained(before,jp.zeros((1,3),jp.float32),settings.reshape(1,7))
        final=after.reshape(6)
        angular_basis=jac[3:6,dof+3:dof+6]
        angular=angular_basis.T@final[3:6]
        angular=jp.where(jp.all(after[:,1,:]==before[:,1,:]),qvel[dof+3:dof+6],angular)
        linear=final[:3]-jac[:3,dof+3:dof+6]@angular
        # Reconstruct the final free-joint velocity directly. Adding a large
        # negative delta to a large initial angular speed leaves cancellation
        # residue even when the source cap asks for exactly zero velocity.
        # Preserve an exact no-op when the source helper made no change.
        local=jp.where(jp.all(after==before),qvel[dof:dof+6],jp.concatenate((linear,angular)))
        change=select.T@(local-qvel[dof:dof+6])
        impulse=mass_factor.T@(mass_factor@change)
        result=jp.concatenate((qvel[:dof],local,qvel[dof+6:]))
        return result,change,impulse,before.reshape(2,3),after.reshape(2,3)
    return payload
