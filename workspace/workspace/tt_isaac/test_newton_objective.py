"""Line-search cancellation and the unchanged elliptic cone potential."""
import os
os.environ['JAX_PLATFORMS']='cpu'
from types import SimpleNamespace
import unittest
import numpy as np
import jax.numpy as jp
from mujoco.mjx._src.types import ConeType,JacobianType
from .jax_newton import cone_terms,cost_features,objective_change


class NewtonObjective(unittest.TestCase):
    def setup_data(self,contacts=False):
        model=SimpleNamespace(nv=2,opt=SimpleNamespace(cone=ConeType.ELLIPTIC,impratio=1.,jacobian=JacobianType.DENSE))
        jac=jp.asarray([[1.,0.],[0.,1.],[0.,.1]]) if contacts else jp.zeros((0,2))
        data=SimpleNamespace(nl=0,ne=0,nf=0,qM=jp.eye(2),qacc_smooth=jp.zeros(2),
            efc_J=jac,efc_D=jp.ones(jac.shape[0]),efc_aref=jp.zeros(jac.shape[0]),
            contact=SimpleNamespace(dim=np.array([3] if contacts else [],dtype=int),
                                   friction=jp.full((1 if contacts else 0,5),.5)))
        return model,data

    def test_small_improvement_survives_large_constant_energy(self):
        model,data=self.setup_data()
        before=jp.asarray([100000.,1.]);after=jp.asarray([100000.,.999])
        expected=.5*(float(after[1])**2-1.)
        actual=float(objective_change(model,data,before,after))
        self.assertAlmostEqual(actual,expected,places=8)
        naive=float(.5*jp.dot(after,after)-.5*jp.dot(before,before))
        self.assertEqual(naive,0.)
        self.assertLess(actual,0.)

    def test_weighted_residuals_preserve_potential_in_all_cone_regions(self):
        model,data=self.setup_data(True)
        for acceleration in ([-3.,.1],[-.1,1.],[2.,.1]):
            acceleration=jp.asarray(acceleration)
            expected=cone_terms(model,data,acceleration)[0]
            residual,weight=cost_features(model,data,acceleration)
            np.testing.assert_allclose(.5*jp.sum(weight*residual**2),expected,rtol=1e-6,atol=1e-7)
        # A region crossing must preserve the full cost difference too.
        before=jp.asarray([-3.,.1]);after=jp.asarray([-.1,1.])
        expected=.5*(jp.dot(after,after)-jp.dot(before,before))
        expected+=cone_terms(model,data,after)[0]-cone_terms(model,data,before)[0]
        np.testing.assert_allclose(objective_change(model,data,before,after),expected,rtol=1e-6,atol=1e-6)


if __name__=='__main__':unittest.main()
