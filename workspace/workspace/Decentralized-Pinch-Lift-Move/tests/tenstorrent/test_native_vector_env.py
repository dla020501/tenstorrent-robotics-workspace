"""실제 CPU PhysX worker 두 개로 partial reset·입력 거부·정리·오류 전달을 검사한다."""
import json
import numpy as np
import pytest
from decplm_mujoco.physx_vector_env import PhysXVectorEnv


def test_native_initial_clock_preserves_physics_and_independent_timers(tmp_path):
    from decplm_mujoco.experiments.audit_episode_training_contract import native_clock_case
    assert native_clock_case(tmp_path)['passed']


def test_native_partial_reset_preserves_other_environment_and_closes_workers(tmp_path):
    env=PhysXVectorEnv(2,seed=42,training=True,low_noise=False,episode_seconds=.12,directory=tmp_path/'workers')
    children=list(env._children)
    try:
        for _ in range(2):env.step(np.zeros((2,2,9)),lambda obs:np.zeros((4,12)))
        before_actor,before_critic=env.observations();other_pose=env.data[1].qpos.copy()
        actor,critic=env.reset([0])
        assert env._states[0]['physics']['simulation_seconds']==0.
        assert env._states[1]['physics']['simulation_seconds']==pytest.approx(.04)
        np.testing.assert_array_equal(actor[1],before_actor[1]);np.testing.assert_array_equal(critic[1],before_critic[1])
        np.testing.assert_array_equal(env.data[1].qpos,other_pose)
        assert np.isfinite(actor).all() and np.isfinite(critic).all()
        with pytest.raises(FloatingPointError):env.step(np.full((2,2,9),np.nan),lambda obs:np.zeros((4,12)))
        np.testing.assert_array_equal(env.observations()[0],actor)
        assert all(p.is_alive() for p in children)
    finally:env.close()
    assert all(not p.is_alive() for p in children)
    audits=json.loads((tmp_path/'workers/env-0000/reset_audits.json').read_text())
    assert len(audits)==2 and all(c['passed'] for a in audits for c in a['native_property_checks'])
    randomization=json.loads((tmp_path/'workers/env-0000/randomization.json').read_text())
    assert randomization['profile']=='released_finetune_ranges'
    assert {'mass','inertia','jointStiffness','jointDamping','staticFriction','dynamicFriction'} <= {v['attribute'] for v in randomization['property_checks']}
    assert all(v['passed'] for v in randomization['property_checks'])


def test_native_worker_error_reaches_parent_without_retry(tmp_path):
    env=PhysXVectorEnv(1,training=False,low_noise=False,directory=tmp_path/'workers')
    children=list(env._children)
    try:
        env._connections[0].send(('invalid-command-for-contract-test',None))
        with pytest.raises(RuntimeError,match='모르는 worker 요청'):env._receive(0,'step')
    finally:env.close()
    assert all(not p.is_alive() for p in children)
