"""PhysX isotropic material combination and TGS friction-pair projection.

Equations follow pinned PhysX source; the pair projection is not a complete
TGS/contact-patch solver and supplies no task or PhysX-equivalence credit.
"""
POLICY='source-physx-material-pair-v1'


def pair_coefficients(properties,modes,pairs):
    import jax.numpy as jp
    a=properties[pairs[:,0]];b=properties[pairs[:,1]]
    selected=jp.maximum(modes[pairs[:,0]],modes[pairs[:,1]])
    mode=jp.stack((selected[:,0],selected[:,0],selected[:,1]),axis=1)
    raw=jp.where(mode==0,.5*(a+b),jp.where(mode==1,jp.minimum(a,b),
        jp.where(mode==2,a*b,jp.maximum(a,b))))
    dynamic=jp.maximum(raw[:,1],0.)
    return jp.stack((jp.maximum(raw[:,0],dynamic),dynamic,raw[:,2]),axis=1)


def friction_pair(potential,normal_impulse,static,dynamic,scale,previous):
    import jax.numpy as jp
    magnitude=jp.sqrt(jp.sum(potential*potential,axis=1))
    broken=magnitude>static*normal_impulse*scale
    limited=jp.where(broken,jp.minimum(dynamic*normal_impulse*scale,magnitude),magnitude)
    ratio=jp.where(magnitude>0,limited/jp.where(magnitude>0,magnitude,1.),0.)
    applied=ratio[:,None]*potential
    return applied,broken.astype(jp.float32),applied-previous
