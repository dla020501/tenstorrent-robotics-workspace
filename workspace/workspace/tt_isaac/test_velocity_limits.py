"""Independent kinetic projection and momentum checks, CPU only."""
import os
os.environ['JAX_PLATFORMS']='cpu'
import unittest
import numpy as np
try:
    import jax
    import jax.numpy as jnp
except ModuleNotFoundError as error:
    raise unittest.SkipTest('Run velocity references with .venv-mjx') from error
from scipy.optimize import lsq_linear
from .jax_velocity_limits import response,sweep


def solve(mass,raw,dofs,limits):
    columns=response(jnp.asarray(mass,dtype=jnp.float32),dofs)
    step=jax.jit(lambda v,p:sweep(v,p,columns,dofs,jnp.asarray(limits,dtype=jnp.float32)))
    free_velocity=jnp.asarray(raw,dtype=jnp.float32);impulse=jnp.zeros(len(dofs))
    for _ in range(512):
        velocity,impulse,done,residual=step(free_velocity,impulse)
        if int(done):break
    else:raise AssertionError(('Speed projection failed to converge',float(residual)))
    return np.asarray(velocity),np.asarray(impulse),np.asarray(columns)


class VelocityLimitReferences(unittest.TestCase):
    def test_one_joint_limit_propagates_a_coupled_body_velocity_and_only_one_impulse(self):
        mass=np.array([[2.,1.],[1.,2.]])
        velocity,impulse,_=solve(mass,[4.,0.],np.array([0]),[2.])
        np.testing.assert_allclose(velocity,[2.,1.],atol=1e-6)
        np.testing.assert_allclose(impulse,[-3.],atol=1e-6)
        np.testing.assert_allclose(mass@(velocity-[4.,0.]),[-3.,0.],atol=1e-6)


    def test_several_active_bounds_match_independent_bounded_least_squares(self):
        rng=np.random.default_rng(31)
        for n in (2,8,18):
            a=rng.normal(size=(n,n));mass=(a@a.T+2*np.eye(n)).astype('float32')
            raw=(rng.normal(size=n)*5).astype('float32');dofs=np.arange(0,n,2);limits=np.ones(len(dofs))*1.7
            velocity,impulse,_=solve(mass,raw,dofs,limits)
            lower=np.full(n,-np.inf);upper=-lower;lower[dofs]=-limits;upper[dofs]=limits
            chol=np.linalg.cholesky(mass.astype('float64')).T
            expected=lsq_linear(chol,chol@raw,bounds=(lower,upper),method='bvls',tol=1e-13)
            assert expected.success
            np.testing.assert_allclose(velocity,expected.x,rtol=2e-5,atol=3e-5)
            desired=np.zeros(n);desired[dofs]=impulse
            np.testing.assert_allclose(mass@(velocity-raw),desired,rtol=2e-5,atol=3e-5)
            assert np.max(np.abs(velocity[dofs])-limits)<3e-6
            assert velocity@mass@velocity<=raw@mass@raw+1e-4


    def test_inactive_limits_preserve_all_velocities_and_zero_reaction(self):
        mass=np.array([[3.,.8],[.8,2.]])
        raw=np.array([.1,-.2],dtype='float32')
        velocity,impulse,_=solve(mass,raw,np.array([0,1]),[2.,2.])
        np.testing.assert_array_equal(velocity,raw)
        np.testing.assert_array_equal(impulse,[0.,0.])
