"""Analytic, boundary, tiling and host-fallback checks for the real SFPU kernel."""
from dataclasses import replace
import fcntl
from unittest.mock import patch

import numpy as np

from . import verify_coupled
from .device import create_device
from .fallback_audit import DeviceOnlyGuard
from .physics import Config, initial_spatial_state, joint_anchors, reference_step
from .storage import DATA, now, write_json, device_lock_path


def numerical_case(c, schedule, random_state=False):
    p,v = initial_spatial_state(c)
    anchors = joint_anchors(c)
    if random_state:
        rng = np.random.default_rng(12)
        p[:,0] = anchors[:,0]+rng.uniform(-c.joint_limit,c.joint_limit,c.environments)
        v[:,0] = rng.uniform(-4,4,c.environments)
    backend = create_device(c,p,v,anchors)
    errors = [0.,0.]
    try:
        actual = backend.snapshot()
        assert np.array_equal(actual[0],p) and np.array_equal(actual[1],v), "Preparation changed initial state"
        with DeviceOnlyGuard(backend.tt) as negative:
            try:
                backend.tt.to_torch(backend.state['q'])
            except RuntimeError:
                pass
            else:
                raise AssertionError("Host-transfer negative control failed")
        assert negative.calls['host_transfer_or_fallback']==1
        for count in schedule:
            with DeviceOnlyGuard(backend.tt) as guard:
                # No invocation of the Python TT-NN equation path is allowed.
                with patch.object(backend,"compute",side_effect=AssertionError("Unfused equations invoked")):
                    backend.step_many(count)
                    backend.tt.synchronize_device(backend.mesh)
            assert not guard.calls['host_transfer_or_fallback'] and not guard.calls['golden_function']
            assert guard.calls['device_outputs_checked']==0, "Per-op math was executed"
            for _ in range(count):
                p,v = reference_step(p,v,c,anchors)
            x,w = backend.snapshot()
            errors = [max(errors[0],float(abs(x-p).max())),max(errors[1],float(abs(w-v).max()))]
            assert np.isfinite(x).all() and np.isfinite(w).all()
            assert max(errors)<=1e-3,(c,errors)
            assert backend.diagnostics()['max_joint_limit_violation_m']<=1e-6
        return {'passed':True,'environments':c.environments,'steps':sum(schedule),
                'random_state':random_state,'max_position_error_m':errors[0],
                'max_velocity_error_m_s':errors[1],'no_host_transfer_or_python_fallback':True,
                'initial_state_preserved':True,'device':backend.metadata()}
    finally:
        backend.close()


def main():
    DATA.mkdir(parents=True,exist_ok=True)
    report = {'passed':False,'state':'running','analytic_cases':[],'numerical_cases':[],'checked_at':now()}
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            verify_coupled.EXECUTION_MODE = 'fused'
            verify_coupled._joint_cases(lambda case:report['analytic_cases'].append(case))
            base = Config(scenario='prismatic',execution_mode='fused',steps=360)
            for n in (1,37,1025,8192):
                for sign in (1,-1):
                    c=replace(base,environments=n,joint_force=sign*50,joint_stiffness=0,
                              joint_damping=0,joint_limit=.5,joint_displacement=0).validate()
                    # Mix single, full and partial chunks; 361 steps total.
                    report['numerical_cases'].append(numerical_case(c,[1]+[6]*59+[4,2],True))
            for damping,stiffness,mass in ((0,8,1),(5.656854249,8,1),(20,1000,.1)):
                c=replace(base,environments=1025,joint_damping=damping,joint_stiffness=stiffness,
                          joint_mass=mass,dt=.001 if mass==.1 else base.dt).validate()
                report['numerical_cases'].append(numerical_case(c,[6]*60,True))
            for batch in (1,32):
                c=replace(base,environments=37,trace_batch=batch).validate()
                report['numerical_cases'].append(numerical_case(c,[32,7,1,33],True))
            report.update(passed=True,state='passed')
        except BaseException as exc:
            report.update(state='failed',error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            report['checked_at']=now()
            write_json(DATA/'fused-verification.json',report)
    print('Fused verified:',len(report['analytic_cases']),'analytic,',len(report['numerical_cases']),'numerical')


if __name__=='__main__':
    main()
