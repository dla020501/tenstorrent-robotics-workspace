"""Equivalent block algebra for MJX's elliptic Newton contact Hessian."""


def elliptic_hessian(model,data,context):
    """Compute J.T (diag(D active) + blockdiag(H)) J without dense nefc².

    MJX stores contacts consecutively, grouped by condim. Use those same rows
    and all contacts, including inactive rows; no culling or friction change.
    """
    import jax.numpy as jnp
    import numpy as np
    from mujoco.mjx._src import support
    jac=data.efc_J
    hessian=jac.T@((data.efc_D*context.active)[:,None]*jac)
    dims=data.contact.dim[data.contact.dim>1]
    addresses=data.contact.efc_address[data.contact.dim>1]
    offset=0
    for dimension in (3,4,6):
        count=int(np.sum(dims==dimension))
        if not count:continue
        rows=addresses[dims==dimension]
        start=int(rows[0]);stop=start+count*dimension
        if not np.array_equal(rows,np.arange(start,stop,dimension)):
            raise ValueError('Contact Hessian requires MJX contiguous condim rows')
        block=jac[start:stop].reshape(count,dimension,model.nv)
        cone=context.h[offset:offset+count,:dimension,:dimension]
        product=jnp.einsum('bij,bjk->bik',cone,block)
        hessian=hessian+jnp.einsum('bji,bjk->ik',block,product)
        offset+=count
    return support.full_m(model,data)+hessian


def elliptic_gradient(model,data,context):
    import jax
    gradient=context.Ma-data.qfrc_smooth-context.qfrc_constraint
    hessian=elliptic_hessian(model,data,context)
    factor=jax.scipy.linalg.cho_factor(hessian)
    preconditioned=jax.scipy.linalg.cho_solve(factor,gradient)
    return context.replace(grad=gradient,Mgrad=preconditioned)


def install():
    import numpy as np
    import jax
    import jax.numpy as jnp
    from mujoco.mjx._src import solver
    from mujoco.mjx._src import constraint,support
    from mujoco.mjx._src.types import ConeType,SolverType
    original=solver._update_gradient

    def update_gradient(model,data,context):
        if model.opt.solver!=SolverType.NEWTON or model.opt.cone!=ConeType.ELLIPTIC:
            return original(model,data,context)
        return elliptic_gradient(model,data,context)

    solver._update_gradient=update_gradient
    original_contact=constraint._efc_contact_elliptic

    def all_elliptic_contacts(model,data,condim):
        if condim!=3 or not np.all(data.contact.dim==3):
            return original_contact(model,data,condim)
        # The upstream function gathers every contact through an identity index
        # array in this case. Avoid materializing a 4429² selection tensor.
        @jax.vmap
        def rows(contact):
            pos=contact.dist-contact.includemargin;active=pos<0
            body1,body2=jnp.asarray(model.geom_bodyid)[contact.geom]
            jac1,_=support.jac(model,data,contact.pos,body1)
            jac2,_=support.jac(model,data,contact.pos,body2)
            jac=contact.frame@(jac2-jac1).T
            invweight=model.body_invweight0[body1,0]+model.body_invweight0[body2,0]
            friction_ref=contact.solreffriction+contact.solref*~contact.solreffriction.any()
            solref=jnp.concatenate((contact.solref[None],jnp.tile(friction_ref,(2,1))))
            ratio=jnp.square(contact.friction[0])/jnp.square(contact.friction[1:2])
            inv=jnp.stack((invweight,invweight/model.opt.impratio))
            inv=jnp.concatenate((inv,inv[1]*ratio))
            position=jnp.stack((pos,jnp.zeros_like(pos),jnp.zeros_like(pos)))
            return constraint._row(jac*active,position*active,pos,inv,solref,contact.solimp,
                                   contact.includemargin,jnp.zeros_like(pos))
        return jax.tree_util.tree_map(jnp.concatenate,rows(data.contact))

    constraint._efc_contact_elliptic=all_elliptic_contacts
