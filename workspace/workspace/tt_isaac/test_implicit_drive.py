"""Endpoint force bounds and coupled reaction, independently solved in float64."""
import os
os.environ['JAX_PLATFORMS']='cpu'
import unittest
import numpy as np
import jax
import jax.numpy as jp
from scipy.optimize import minimize
from .jax_implicit_drive import terms,cost_change


class ImplicitDrive(unittest.TestCase):
    def spec(self):
        return {'dofs':np.array([1]),'stiffness':np.array([200.],dtype='float32'),
                'damping':np.array([25.],dtype='float32'),'maximum':np.array([9.8],dtype='float32'),
                'selector':np.array([[0.],[1.]],dtype='float32'),'dt':.005}

    def test_potential_gradient_is_bounded_endpoint_torque(self):
        spec=self.spec();intercept=jp.array([20.])
        for value in (-1000.,0.,100.,1000.):
            a=jp.array([3.,value]);cost,torque,hdiag=terms(spec,intercept,a)
            gradient=jax.grad(lambda x:terms(spec,intercept,x)[0])(a)
            np.testing.assert_allclose(gradient,-torque,rtol=1e-6,atol=1e-5)
            self.assertLessEqual(float(abs(torque[1])),float(np.float32(9.8)))
            self.assertTrue(np.all(np.asarray(hdiag)>=0))

    def test_coupled_saturated_drive_does_not_create_unbounded_damping(self):
        spec=self.spec();M=np.array([[2.,.01],[.01,.001]],dtype='float64')
        external=np.array([0.,-10.]);intercept=20.;coefficient=26.;dt=.005;limit=9.8
        def potential(a):
            raw=intercept-coefficient*dt*a[1];absraw=abs(raw)
            drive=(.5*min(absraw,limit)**2+limit*max(absraw-limit,0))/(coefficient*dt)
            return .5*a@M@a-external@a+drive
        def gradient(a):
            return M@a-external-np.array([0.,np.clip(intercept-coefficient*dt*a[1],-limit,limit)])
        result=minimize(potential,np.zeros(2),jac=gradient,method='BFGS',options={'gtol':1e-9})
        expected=np.linalg.solve(M,external+np.array([0.,limit]))
        np.testing.assert_allclose(result.x,expected,rtol=1e-6,atol=1e-6)
        _,torque,_=terms(spec,jp.array([intercept]),jp.asarray(result.x,dtype='float32'))
        np.testing.assert_allclose(M@result.x,external+torque,atol=1e-6)
        # The free base must recoil under the internal articulated response.
        self.assertGreater(result.x[0],0.)
        self.assertLess(result.x[1],-200.)

    def test_stable_potential_change_in_saturated_and_transition_regions(self):
        spec=self.spec();intercept=jp.array([20.])
        for before,after in ((0.,.01),(100.,100.01),(100.,200.),(-10000.,-9999.99)):
            a=jp.array([0.,before]);b=jp.array([0.,after])
            # Independent double-precision Huber energies.
            coefficient=26.;maximum=float(np.float32(9.8));dt=.005
            def energy(acc):
                raw=20.-coefficient*dt*float(acc[1]);x=abs(raw)
                return (.5*min(x,maximum)**2+maximum*max(x-maximum,0))/(coefficient*dt)
            np.testing.assert_allclose(cost_change(spec,intercept,a,b),energy(b)-energy(a),rtol=2e-4,atol=3e-4)


if __name__=='__main__':unittest.main()
