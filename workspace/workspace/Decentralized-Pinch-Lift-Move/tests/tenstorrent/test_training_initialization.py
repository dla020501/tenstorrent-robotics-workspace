"""체크포인트 학습률과 Adam moment가 실제로 복원되는지 검사한다."""
import torch
from decplm_mujoco.policy import load_policy
from decplm_mujoco.paths import HIGH_CHECKPOINT
from decplm_mujoco.training_init import build_optimizer


def test_checkpoint_lr_and_adam_moments_restored():
    policy=load_policy();optimizer,audit=build_optimizer(policy)
    saved=torch.load(HIGH_CHECKPOINT,map_location='cpu',weights_only=True)['optimizer_state_dict']
    assert optimizer.param_groups[0]['lr']==saved['param_groups'][0]['lr']
    assert audit['optimizer_state_restored'] and not audit['environment_rng_restored']
    for actual,expected in zip(optimizer.state.values(),saved['state'].values()):
        torch.testing.assert_close(actual['exp_avg'],expected['exp_avg'])
        torch.testing.assert_close(actual['exp_avg_sq'],expected['exp_avg_sq'])
        assert actual['step']==expected['step']


def test_explicit_fresh_configuration_reproduces_previous_initialization():
    optimizer,audit=build_optimizer(load_policy(),mode='fresh',learning_rate=.001)
    assert not optimizer.state and optimizer.param_groups[0]['lr']==.001
    assert not audit['optimizer_state_restored']
