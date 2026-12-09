"""Body-local persistent wrenches to world-space force/torque at each COM."""
POLICY='decplm-body-local-wrench-v1'


def transform(xmat,local_wrench):
    import jax.numpy as jp
    force=jp.sum(xmat*local_wrench[:,:3][:,None,:],axis=-1)
    torque=jp.sum(xmat*local_wrench[:,3:][:,None,:],axis=-1)
    return (jp.concatenate((force,torque),axis=-1),)
