"""World-COM spatial TGS row preparation and scalar normal-row iteration.

Equations follow pinned PhysX 5.4.2 extended/articulated contact preparation.
These functions do not constitute the complete TGS articulation/time integrator.
Settings remain explicit inputs; SDK defaults alone do not prove Isaac binding.
"""
import numpy as np
import jax.numpy as jp

from .jax_friction_patches import cross, dot

NORMAL_FIELDS=25
FRICTION_FIELDS=26


def ancestor_mask(model):
    mask=np.zeros((model.nbody,model.nv),np.float32)
    for body in range(model.nbody):
        current=body
        while current:
            start=int(model.body_dofadr[current]);count=int(model.body_dofnum[current])
            if count:mask[body,start:start+count]=1
            current=int(model.body_parentid[current])
    return mask


def body_jacobian_function(model):
    ancestor=jp.asarray(ancestor_mask(model))
    roots=jp.asarray(np.eye(model.nbody,dtype=np.float32)[model.body_rootid])
    def jacobian(cdof,subtree_com,xipos):
        offset=xipos-roots@subtree_com
        linear=cdof[:,3:][None,:,:]+cross(cdof[:,:3][None,:,:],offset[:,None,:])
        angular=jp.broadcast_to(cdof[:,:3][None,:,:],linear.shape)
        return jp.transpose(jp.concatenate((linear,angular),axis=2)*ancestor[:,:,None],(0,2,1))
    return jacobian


def body_response(jacobian,inverse_mass,articulation_mask,cfm_scale):
    """Full-chain impulse response; CFM scales the largest linear diagonal."""
    response=jp.einsum('bin,nm,bjm->bij',jacobian,inverse_mass,jacobian)
    diagonal=jp.stack((response[:,0,0],response[:,1,1],response[:,2,2]),axis=1)
    cfm=articulation_mask*cfm_scale*jp.max(diagonal,axis=1)
    return response,cfm


def response(impulse,spatial_response):
    return jp.einsum('nbij,nbj->nbi',spatial_response,impulse)


def normal_prepare(contact,com,velocity,spatial_response,settings):
    """Prepare independent rows in a physical world spatial basis.

    contact[N,13]: point3, normal3, separation, restDistance, restitution,
    targetVelocity3, maxImpulse. Noncompliant restitution must be nonnegative.
    settings[N,8]: totalDt, subDt, biasCoefficient, bounceThreshold, pairCFM,
    solverOffsetSlop, kinematicA, kinematicB. Rigid world-inertia preconditioning
    is expressed through the equivalent six-dimensional spatial response.
    """
    n=contact[:,3:6];penetration=contact[:,6]-contact[:,7]
    lever=contact[:,:3][:,None,:]-com
    ra=cross(lever[:,0,:],n);rb=cross(lever[:,1,:],n)
    angular=dot(velocity[:,0,3:],ra)-dot(velocity[:,1,3:],rb)
    linear=dot(velocity[:,0,:3],n)-dot(velocity[:,1,:3],n)
    ratio=jp.where(linear==0,1.,angular/jp.where(linear==0,1.,linear))
    slop=settings[:,5]*jp.maximum(ratio,1.)
    ra=jp.where(jp.abs(ra)<slop[:,None],0.,ra);rb=jp.where(jp.abs(rb)<slop[:,None],0.,rb)
    impulse=jp.stack((jp.concatenate((n,ra),axis=1),-jp.concatenate((n,rb),axis=1)),axis=1)
    delta=response(impulse,spatial_response)
    unit=jp.sum(impulse*delta,axis=(1,2))
    reciprocal=jp.where(unit>0,1./jp.where(unit>0,unit+settings[:,4],1.),0.)
    relative=angular+linear
    penetration_inv_dt=penetration/settings[:,0]
    bounce=(contact[:,8]>0)&(settings[:,3]>relative)&(-relative>penetration_inv_dt)
    target=jp.where(bounce,-relative*contact[:,8],0.)+dot(contact[:,9:12],n)
    initial=jp.maximum((target-penetration_inv_dt-relative)*reciprocal,0.)
    bounce_ratio=settings[:,0]+jp.where(bounce,penetration/jp.where(relative==0,1.,relative),-settings[:,0])
    separation=penetration+target*bounce_ratio
    target=target-jp.where(settings[:,6]>0,dot(velocity[:,0,:3],n)+dot(velocity[:,0,3:],ra),0.)
    target=target+jp.where(settings[:,7]>0,dot(velocity[:,1,:3],n)+dot(velocity[:,1,3:],rb),0.)
    bias=-jp.where(penetration>0,1./settings[:,1],jp.minimum(.8,settings[:,2])/settings[:,1])
    return jp.concatenate((ra,separation[:,None],rb,reciprocal[:,None],target[:,None],bias[:,None],
        reciprocal[:,None],contact[:,12:13],delta[:,0,:],delta[:,1,:],initial[:,None]),axis=1)


def normal_step(row,normal,velocity,motion,previous,settings):
    """One row update; settings[N,3]: negative maxPenBias,minPen,elapsedTime."""
    ra,rb=row[:,:3],row[:,4:7]
    normal_velocity=dot(velocity[:,0,:3],normal)+dot(velocity[:,0,3:],ra)-dot(velocity[:,1,:3],normal)-dot(velocity[:,1,3:],rb)
    delta_bias=dot(normal,motion[:,0,:3]-motion[:,1,:3])+dot(motion[:,0,3:],ra)-dot(motion[:,1,3:],rb)-row[:,8]*settings[:,2]
    separation=jp.maximum(settings[:,1],row[:,3]+delta_bias)
    bias=jp.minimum(-settings[:,0],row[:,9]*separation)
    increment=jp.maximum(bias*row[:,10]-(normal_velocity-row[:,8])*row[:,7],-previous)
    impulse=jp.minimum(previous+increment,row[:,11]);change=impulse-previous
    delta=jp.stack((row[:,12:18],row[:,18:24]),axis=1)
    return velocity+delta*change[:,None,None],impulse,change


def friction_prepare(normal,com,lever,velocity,spatial_response,target_velocity,settings):
    """Two tangent rows at ONE persistent anchor in a world spatial basis.

    lever[N,2,3] is the rotated COM-local anchor, settings[N,8]: subDt,
    biasCoefficient,offsetSlop,CFM,disableStrong,frictionScale,kinematicA/B.
    """
    relative=velocity[:,0,:3]-velocity[:,1,:3]
    tangent=relative-normal*dot(normal,relative)[:,None]
    fallback0=jp.stack((jp.zeros_like(normal[:,0]),-normal[:,2],normal[:,1]),axis=1)
    fallback1=jp.stack((-normal[:,1],normal[:,0],jp.zeros_like(normal[:,0])),axis=1)
    fallback=jp.where((jp.abs(normal[:,0])<.70710678)[:,None],fallback0,fallback1)
    t0=jp.where((dot(tangent,tangent)>.0001)[:,None],tangent,fallback)
    t0=t0/jp.sqrt(dot(t0,t0))[:,None];t1=cross(normal,t0)
    error=(com[:,0,:]+lever[:,0,:])-(com[:,1,:]+lever[:,1,:])
    rows=[]
    for t in (t0,t1):
        ra=cross(lever[:,0,:],t);rb=cross(lever[:,1,:],t)
        ra=jp.where(jp.abs(ra)<settings[:,2:3],0.,ra);rb=jp.where(jp.abs(rb)<settings[:,2:3],0.,rb)
        impulse=jp.stack((jp.concatenate((t,ra),axis=1),-jp.concatenate((t,rb),axis=1)),axis=1)
        delta=response(impulse,spatial_response);unit=jp.sum(impulse*delta,axis=(1,2))
        multiplier=jp.where(unit>np.finfo(np.float32).eps,jp.minimum(.8,settings[:,1])/jp.where(unit>np.finfo(np.float32).eps,unit+settings[:,3],1.),0.)
        target=dot(target_velocity,t)
        target=target-jp.where(settings[:,6]>0,dot(velocity[:,0,:3],t)+dot(velocity[:,0,3:],ra),0.)
        target=target+jp.where(settings[:,7]>0,dot(velocity[:,1,:3],t)+dot(velocity[:,1,3:],rb),0.)
        bias_scale=jp.where(settings[:,4]>0,0.,.8/settings[:,0])
        rows.append(jp.concatenate((t,ra,rb,dot(error,t)[:,None],target[:,None],multiplier[:,None],bias_scale[:,None],
            settings[:,5:6],delta[:,0,:],delta[:,1,:]),axis=1))
    return jp.stack(rows,axis=1)


def friction_step(row,velocity,motion,previous,coefficients,elapsed,previous_broken):
    """One two-tangent update; coefficients[N,3]: normal impulse, muS,muD."""
    from .jax_materials import friction_pair
    tangent,ra,rb=row[:,:,:3],row[:,:,3:6],row[:,:,6:9]
    relative_motion=motion[:,0,:3]-motion[:,1,:3]
    error=row[:,:,9]+dot(tangent,relative_motion[:,None,:])+dot(ra,motion[:,0,3:][:,None,:])-dot(rb,motion[:,1,3:][:,None,:])-row[:,:,10]*elapsed[:,None]
    normal_velocity=dot(tangent,velocity[:,0,:3][:,None,:]-velocity[:,1,:3][:,None,:])+dot(ra,velocity[:,0,3:][:,None,:])-dot(rb,velocity[:,1,3:][:,None,:])
    bias=error*row[:,:,12]
    potential=previous-(bias-row[:,:,10])*row[:,:,11]-normal_velocity*row[:,:,11]
    impulse,broken,change=friction_pair(potential,coefficients[:,0],coefficients[:,1],coefficients[:,2],row[:,0,13],previous)
    delta_a=jp.sum(row[:,:,14:20]*change[:,:,None],axis=1)
    delta_b=jp.sum(row[:,:,20:26]*change[:,:,None],axis=1)
    return velocity+jp.stack((delta_a,delta_b),axis=1),impulse,jp.maximum(broken,previous_broken),change
