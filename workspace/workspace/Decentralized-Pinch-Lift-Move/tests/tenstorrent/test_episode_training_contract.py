"""원본 timeout 보정·다른 로봇 실패·초기 시계의 회귀를 검사한다."""
import ast
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pytest
import torch
from decplm_mujoco.episode_contract import agent_timeouts,validate_initial_steps
from decplm_mujoco.env import MuJoCoVectorEnv
from decplm_mujoco.paths import ROOT
from decplm_mujoco.train import compute_gae
from decplm_mujoco.experiments.audit_episode_training_contract import REFERENCE,gae_case,timeout_case


@pytest.mark.skipif(not (REFERENCE/'ppo.py').exists(),reason='고정한 RSL-RL v2.3.0 원본 필요')
def test_timeout_gae_matches_actual_pinned_rsl_implementation():
    result=gae_case()
    assert result['passed'] and result['before_max_abs_error']>.1


def test_healthy_robot_timeout_matches_actual_public_wrapper():
    assert timeout_case()['passed']


def test_timeout_uses_current_value_and_does_not_depend_on_reset_state():
    args=[torch.tensor([[2.,2.]]),torch.tensor([[1.,1.]]),torch.tensor([[999.,999.]]),
          torch.tensor([[True,False]]),torch.tensor([[True,True]])]
    _,returns=compute_gae(*args,gamma=.5)
    torch.testing.assert_close(returns,torch.tensor([[2.,2.5]]))
    args[2].fill_(-999.)
    torch.testing.assert_close(compute_gae(*args,gamma=.5)[1],returns)
    with pytest.raises(ValueError):compute_gae(*[t[:,:1] for t in args[:-1]],torch.tensor([[False]]),timeouts=torch.tensor([[True]]))


def test_mujoco_initial_clock_changes_counter_without_advancing_physics_or_command_timer():
    source=ROOT/'drail_learning/rsl_rl_demarl/rsl_rl_demarl/runners/on_policy_runner.py'
    cls=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='OnPolicyRunner')
    learn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='learn')
    block=next(n for n in learn.body if isinstance(n,ast.If) and isinstance(n.test,ast.Name) and n.test.id=='init_at_random_ep_len')
    fake=SimpleNamespace(env=SimpleNamespace(episode_length_buf=torch.zeros(2,dtype=torch.long),max_episode_length=750))
    with patch.object(torch,'randint_like',return_value=torch.tensor([99,749])) as sample:
        exec(compile(ast.fix_missing_locations(ast.Module(body=[block],type_ignores=[])),str(source),'exec'),
             {'torch':torch,'self':fake,'init_at_random_ep_len':True})
    assert sample.call_args.kwargs['high']==750
    env=MuJoCoVectorEnv(2,training=False,low_noise=False)
    try:
        positions=[d.qpos.copy() for d in env.data];remaining=env.resample_time.copy()
        _,critic=env.set_initial_episode_steps(fake.env.episode_length_buf.numpy())
        np.testing.assert_allclose(env.resample_time-env.elapsed,remaining)
        np.testing.assert_allclose(critic[:,0,19],[1.98,5.])
        for d,position in zip(env.data,positions):
            np.testing.assert_array_equal(d.qpos,position);assert d.time==0.
        assert env.episode_steps.tolist()==[99,749]
        with pytest.raises(RuntimeError):env.set_initial_episode_steps([0,0])
    finally:env.close()


@pytest.mark.parametrize('steps',[[0,750],[-1,0],[0,.5],[np.nan,0],[0]])
def test_invalid_initial_clocks_are_rejected(steps):
    with pytest.raises(ValueError):validate_initial_steps(steps,2,15.,.02)


def test_agent_timeouts_keep_independent_environments_separate():
    actual=agent_timeouts([[True,False],[False,False]],[False,False])
    np.testing.assert_array_equal(actual,[[False,True],[False,False]])
    with pytest.raises(ValueError):agent_timeouts([[True]],[False])
