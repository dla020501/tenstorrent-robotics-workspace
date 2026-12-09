"""Coupled metric projection, including active rows that must be released."""
import os
os.environ['JAX_PLATFORMS']='cpu'
import unittest
import numpy as np
import jax
from scipy.optimize import minimize
from .jax_box_projection import functions


class BoxProjection(unittest.TestCase):
    def solve(self,metric,velocity,dofs,limits):
        initial,iterate=functions(len(velocity),np.asarray(dofs),np.asarray(limits,dtype='float32'))
        initial=jax.jit(initial);iterate=jax.jit(iterate)
        value,signs=initial(velocity.astype('float32'))
        for _ in range(256):
            value,signs,done,residual=iterate(velocity.astype('float32'),metric.astype('float32'),value,signs)
            if bool(done):return np.asarray(value)
        self.fail('Primal metric projection failed to converge')

    def test_internal_constraint_moves_the_unbounded_base(self):
        actual=self.solve(np.array([[2.,1.],[1.,2.]]),np.array([4.,0.]),[0],[2.])
        np.testing.assert_allclose(actual,[2.,1.],atol=1e-6)

    def test_releasing_and_adding_bounds_matches_independent_scipy(self):
        rng=np.random.default_rng(17)
        for _ in range(8):
            matrix=rng.normal(size=(8,8));metric=matrix.T@matrix+np.eye(8)*.5
            velocity=rng.normal(size=8)*5;dofs=np.array([1,2,4,5,7]);limits=np.full(5,1.)
            actual=self.solve(metric,velocity,dofs,limits)
            lower=np.full(8,-np.inf);upper=-lower;lower[dofs]=-limits;upper[dofs]=limits
            objective=lambda x:.5*(x-velocity)@metric@(x-velocity)
            gradient=lambda x:metric@(x-velocity)
            expected=minimize(objective,np.clip(velocity,lower,upper),jac=gradient,
                              bounds=list(zip(lower,upper)),method='L-BFGS-B',
                              options={'gtol':1e-10,'ftol':1e-15,'maxiter':1000})
            np.testing.assert_allclose(actual,expected.x,atol=2e-5,rtol=1e-5)
            self.assertLess(float(np.max(abs(actual[dofs])-limits)),2e-6)


if __name__=='__main__':unittest.main()
