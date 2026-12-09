"""Contact manifold cleanup expressed entirely as device array operations."""

POLICY='unique-fp32-points-v2'
ROUNDING_ULPS=8


def unique_contacts(distance,position,frame,slots_per_pair=4):
    """Keep the first physical point within FP32 arithmetic resolution.

    MJX's four-point selection can repeat the sole valid vertex. Repeated
    identical constraints add artificial stiffness. Clipping the same endpoint
    through two edges can differ by a few FP32 ulps, and native/CPU argmax may
    repeat different endpoints. Compare position, depth AND complete friction
    frame within eight FP32 epsilons at their coordinate scale (minimum1).
    This is about0.95micrometers for the original meter-scale scene, recorded
    as a new physical checkpoint contract. Resolvable distinct points/depths/
    frames survive; pair filtering and static output sizes stay unchanged.
    """
    import jax.numpy as jp
    n=slots_per_pair
    if distance.shape[0]%n:raise ValueError('Contact slots do not form complete geometry pairs')
    dist=distance.reshape(-1,n);pos=position.reshape(-1,n,3);basis=frame.reshape(-1,n,9)
    epsilon=ROUNDING_ULPS*jp.finfo(jp.float32).eps
    def close(first,second):
        scale=jp.maximum(1.,jp.maximum(jp.abs(first),jp.abs(second)))
        return jp.abs(first-second)<=epsilon*scale
    same=close(dist[:,:,None],dist[:,None,:])
    same=same&jp.all(close(pos[:,:,None,:],pos[:,None,:,:]),axis=-1)
    same=same&jp.all(close(basis[:,:,None,:],basis[:,None,:,:]),axis=-1)
    earlier=jp.arange(n)[None,:]<jp.arange(n)[:,None]
    duplicate=jp.any(same&earlier[None,:,:],axis=-1)
    return jp.where(duplicate,jp.ones_like(dist),dist).reshape(distance.shape),position,frame
