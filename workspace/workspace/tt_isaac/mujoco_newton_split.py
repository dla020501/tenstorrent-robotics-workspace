"""Split unchanged contact equations around the small dense linear solve.

This candidate permits a fused device solve instead of thousands of tensor
operations. It is not installed in the verified world until independently tested.
"""
from types import SimpleNamespace
import numpy as np
from .jax_newton import cone_terms, objective_change, cost_features


def matrix_gradient(model,data,acceleration):
    from .jax_contact_solver import elliptic_hessian
    _,force,active,h=cone_terms(model,data,acceleration)
    gradient=data.qM@acceleration-data.qfrc_smooth-data.efc_J.T@force
    matrix=elliptic_hessian(model,data,SimpleNamespace(active=active,h=h))
    return matrix,gradient


def search(model,data,acceleration,direction):
    import jax
    import jax.numpy as jnp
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


def programs(model):
    def state(mass,smooth,free,friction,jac,weight,target):
        return SimpleNamespace(ne=0,nf=0,nl=36,ncon=64,nefc=228,
            qM=mass,qfrc_smooth=smooth,qacc_smooth=free,efc_J=jac,efc_D=weight,efc_aref=target,
            contact=SimpleNamespace(dim=np.full(64,3),efc_address=np.arange(64)*3+36,friction=friction))
    def linear(acceleration,*values):return matrix_gradient(model,state(*values),acceleration)
    def advance(direction,acceleration,*values):return search(model,state(*values),acceleration,direction)
    return linear,advance
