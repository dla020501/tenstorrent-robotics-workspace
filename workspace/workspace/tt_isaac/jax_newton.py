"""Device-array Newton iteration with batched backtracking for decPLM contacts.

The original model's elliptic friction law and constraint impedance are kept.
Only the line-search algorithm changes: parallel halving candidates replace the
unsupported nested StableHLO while loops. A host dispatcher may read one stop
flag; all physics, cost evaluation and candidate selection execute on the NPU.
"""
from types import SimpleNamespace

POLICY='stable-objective-delta-balanced-v1'


def cone_terms(model,data,acceleration):
    import jax.numpy as jnp
    import mujoco
    import numpy as np
    from mujoco.mjx._src.types import ConeType
    if model.opt.cone!=ConeType.ELLIPTIC or data.ne or data.nf or not np.all(data.contact.dim==3):
        raise ValueError('This iteration requires decPLM condim=3, no equality/friction-loss rows')
    jac=data.efc_J;nl=data.nl
    value=jac@acceleration-data.efc_aref
    contact=value[nl:].reshape(-1,3);weight=data.efc_D[nl:].reshape(-1,3)
    friction=data.contact.friction[:,:2]
    mu=friction[:,0]/jnp.sqrt(model.opt.impratio)
    scale=jnp.concatenate((mu[:,None],friction),axis=1)
    u=contact*scale;n=u[:,0];t=jnp.sqrt(jnp.sum(u[:,1:]**2,axis=1))
    bottom=((t<=0)&(n<0))|((t>0)&(mu*n+t<=0))
    middle=(t>0)&(n<mu*t)&(mu*n+t>0)
    dm=weight[:,0]/jnp.maximum(mu*mu*(1+mu*mu),mujoco.mjMINVAL)
    normal=-dm*(n-mu*t)*mu*middle
    tangent=(-normal/(t+(~middle)*mujoco.mjMINVAL))[:,None]*u[:,1:]*friction
    force=weight*-contact*bottom[:,None]+jnp.concatenate((normal[:,None],tangent),axis=1)
    limit_active=value[:nl]<0
    force=jnp.concatenate((data.efc_D[:nl]*-value[:nl]*limit_active,force.reshape(-1)))
    active=jnp.concatenate((limit_active,jnp.repeat(bottom,3)))
    cost=.5*jnp.sum(data.efc_D[:nl]*value[:nl]**2*limit_active)
    cost+=.5*jnp.sum(weight*contact**2*bottom[:,None])+.5*jnp.sum(dm*(n-mu*t)**2*middle)
    # Curvature is only used in the middle zone. Evaluate its inactive branch
    # at finite benign values to avoid zero-multiplied overflow near t=0.
    safe_t=jnp.where(middle,t,1.);safe_n=jnp.where(middle,n,0.)
    safe_u=jnp.where(middle[:,None],u,0.)
    h=(mu*safe_n/jnp.maximum(safe_t**3,mujoco.mjMINVAL))[:,None,None]*safe_u[:,:,None]*safe_u[:,None,:]
    h+=(mu*mu-mu*safe_n/safe_t)[:,None,None]*jnp.eye(3)
    first=jnp.concatenate((jnp.ones((u.shape[0],1)),(-mu/safe_t)[:,None]*safe_u[:,1:]),axis=1)
    lower=jnp.concatenate((first[:,1:,None],h[:,1:,1:]),axis=2)
    h=jnp.concatenate((first[:,None,:],lower),axis=1)
    h*=dm[:,None,None]*scale[:,:,None]*scale[:,None,:]*middle[:,None,None]
    return cost,force,active,jnp.pad(h,((0,0),(0,3),(0,3)))


def cost_features(model,data,acceleration):
    """Residuals and weights for twice the original constraint cost.

    Factoring differences of squares before reduction retains small line-search
    improvements when the full objective is large. The physical cone law and
    its weights remain unchanged.
    """
    import jax.numpy as jnp
    import mujoco
    value=data.efc_J@acceleration-data.efc_aref
    contact=value[data.nl:].reshape(-1,3)
    weight=data.efc_D[data.nl:].reshape(-1,3)
    friction=data.contact.friction[:,:2]
    mu=friction[:,0]/jnp.sqrt(model.opt.impratio)
    u=contact*jnp.concatenate((mu[:,None],friction),axis=1)
    normal=u[:,0];tangent=jnp.sqrt(jnp.sum(u[:,1:]**2,axis=1))
    bottom=((tangent<=0)&(normal<0))|((tangent>0)&(mu*normal+tangent<=0))
    middle=(tangent>0)&(normal<mu*tangent)&(mu*normal+tangent>0)
    dm=weight[:,0]/jnp.maximum(mu*mu*(1+mu*mu),mujoco.mjMINVAL)
    residuals=jnp.concatenate((jnp.minimum(value[:data.nl],0),
                               (contact*bottom[:,None]).reshape(-1),
                               (normal-mu*tangent)*middle))
    weights=jnp.concatenate((data.efc_D[:data.nl],weight.reshape(-1),dm))
    return residuals,weights


def objective_change(model,data,acceleration,candidate):
    """Candidate-minus-current objective, with no subtraction of large totals."""
    import jax.numpy as jnp
    step=candidate-acceleration
    smooth=acceleration-data.qacc_smooth
    inertial=jnp.dot(step,data.qM@smooth)+.5*jnp.dot(step,data.qM@step)
    # Compute row increments directly. Subtracting J@candidate-J@current
    # would lose the very improvement this line search needs to measure.
    value=data.efc_J@acceleration-data.efc_aref
    delta=data.efc_J@step
    nl=data.nl
    old_limit=jnp.minimum(value[:nl],0.)
    new_limit=jnp.minimum(value[:nl]+delta[:nl],0.)
    limit_delta=jnp.where((value[:nl]<0)&(value[:nl]+delta[:nl]<0),
                          delta[:nl],new_limit-old_limit)
    contact=value[nl:].reshape(-1,3);increment=delta[nl:].reshape(-1,3)
    friction=data.contact.friction[:,:2]
    mu=friction[:,0]/jnp.sqrt(model.opt.impratio)
    scale=jnp.concatenate((mu[:,None],friction),axis=1)
    u=contact*scale;du=increment*scale
    def region(v):
        n=v[:,0];t=jnp.sqrt(jnp.sum(v[:,1:]**2,axis=1))
        bottom=((t<=0)&(n<0))|((t>0)&(mu*n+t<=0))
        middle=(t>0)&(n<mu*t)&(mu*n+t>0)
        return n,t,bottom,middle
    n,t,bottom,middle=region(u)
    nn,tt,next_bottom,next_middle=region(u+du)
    old_bottom=contact*bottom[:,None]
    new_bottom=(contact+increment)*next_bottom[:,None]
    bottom_delta=jnp.where((bottom&next_bottom)[:,None],increment,new_bottom-old_bottom)
    # Difference of vector lengths using a difference of squared lengths,
    # with its numerator expanded in du instead of subtracting large squares.
    denominator=jnp.where(t+tt>0,t+tt,1.)
    tangent_delta=jnp.sum(du[:,1:]*(2*u[:,1:]+du[:,1:]),axis=1)/denominator
    old_middle=(n-mu*t)*middle
    new_middle=(nn-mu*tt)*next_middle
    middle_delta=jnp.where(middle&next_middle,du[:,0]-mu*tangent_delta,new_middle-old_middle)
    before=jnp.concatenate((old_limit,old_bottom.reshape(-1),old_middle))
    change=jnp.concatenate((limit_delta,bottom_delta.reshape(-1),middle_delta))
    _,weight=cost_features(model,data,acceleration)
    return inertial+.5*jnp.sum(weight*change*(2*before+change))


def iteration(model,data,acceleration):
    import jax
    import jax.numpy as jnp
    from .jax_contact_solver import elliptic_hessian
    cost,force,active,h=cone_terms(model,data,acceleration)
    gradient=data.qM@acceleration-data.qfrc_smooth-data.efc_J.T@force
    matrix=elliptic_hessian(model,data,SimpleNamespace(active=active,h=h))
    direction=-jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(matrix),gradient)
    alphas=jnp.concatenate((.5**jnp.arange(model.opt.ls_iterations+1,dtype=jnp.float32),jnp.zeros(1)))
    candidates=acceleration[None,:]+alphas[:,None]*direction[None,:]
    def objective(a):
        delta=a-data.qacc_smooth
        return .5*jnp.dot(delta,data.qM@delta)+cone_terms(model,data,a)[0]
    costs=jax.vmap(lambda candidate:objective_change(model,data,acceleration,candidate))(candidates)
    best=jnp.argmin(costs)
    # Tensor-index TTNN slice reads indices on the host inside C++, even when
    # the emitted program contains no explicit readback. Keep selection as
    # device array math, including the selected scalar objective value.
    selected=jnp.arange(candidates.shape[0])==best
    result=jnp.sum(jnp.where(selected[:,None],candidates,0.),axis=0)
    best_change=jnp.sum(jnp.where(selected,costs,0.))
    best_cost=objective(result)
    next_cost,next_force,_,_=cone_terms(model,data,result)
    next_gradient=data.qM@result-data.qfrc_smooth-data.efc_J.T@next_force
    norm=jnp.sqrt(jnp.sum(next_gradient**2))
    scale=model.stat.meaninertia*max(1,model.nv)
    improvement=-best_change
    # A rounded-flat objective cannot certify force equilibrium. An actual
    # failed task step previously stopped with relative residual5.6e-4.
    inertial=data.qM@result
    reaction=data.efc_J.T@next_force
    balance_scale=jnp.maximum(1.,jnp.maximum(jnp.linalg.norm(inertial),
                    jnp.maximum(jnp.linalg.norm(data.qfrc_smooth),jnp.linalg.norm(reaction))))
    balanced=norm/balance_scale<1e-4
    done=(norm/scale<model.opt.tolerance)|((improvement/scale<model.opt.tolerance)&balanced)
    return result,next_force,data.efc_J.T@next_force,done.astype(jnp.uint32),best_cost,norm
