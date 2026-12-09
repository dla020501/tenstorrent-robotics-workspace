"""NPU용 수식이 원본 PPO의 손실·미분·갱신 계약을 유지하는지 CPU에서 독립 대조한다.

실제 장치 실행과 CPU fallback 검사는 별도 verify 명령에서 수행한다.
"""
import copy

import pytest
import torch

from decplm_mujoco.npu_math import clip_grad_norm_npu, gaussian_statistics, sum_fp32
from decplm_mujoco.policy import ActorCritic
from decplm_mujoco.train import ppo_loss


@pytest.mark.parametrize('dim', [None, 0, 1, -1])
@pytest.mark.parametrize('keepdim', [False, True])
def test_reduction_output_and_vjp_match_torch(dim, keepdim):
    torch.manual_seed(31)
    x = torch.randn(3, 5, 7, requires_grad=True)
    reference = x.detach().clone().requires_grad_()
    actual = sum_fp32(x, dim, keepdim)
    expected = reference.sum(dim=dim, keepdim=keepdim)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
    direction = torch.randn_like(expected)
    actual.backward(direction)
    expected.backward(direction)
    torch.testing.assert_close(x.grad, reference.grad)


def test_gaussian_values_and_gradients_match_distribution():
    torch.manual_seed(17)
    mean = torch.randn(13, 9, requires_grad=True)
    std = torch.linspace(.01, .25, 9).requires_grad_()
    actions = mean.detach() + torch.randn_like(mean) * std.detach()
    actual = gaussian_statistics(mean, std, actions)
    expected_dist = torch.distributions.Normal(mean, std)
    expected = expected_dist.log_prob(actions).sum(-1), expected_dist.entropy().sum(-1)
    for left, right in zip(actual, expected):
        torch.testing.assert_close(left, right, atol=5e-6, rtol=1e-5)
    actual_grad = torch.autograd.grad(actual[0].mean() + .005 * actual[1].mean(), (mean, std))
    expected_grad = torch.autograd.grad(expected[0].mean() + .005 * expected[1].mean(), (mean, std))
    for left, right in zip(actual_grad, expected_grad):
        torch.testing.assert_close(left, right, atol=3e-5, rtol=1e-5)


def test_ppo_clipped_branches_and_adam_update_match_original():
    torch.manual_seed(42)
    reference = ActorCritic()
    actual = copy.deepcopy(reference)
    actual._npu_training = True
    obs, critic = torch.randn(18, 52), torch.randn(18, 104)
    with torch.no_grad():
        distribution = reference.distribution(obs)
        actions = distribution.sample()
        # 비율 0.8 미만·구간 내부·1.2 초과, 양/음 advantage를 모두 점검한다.
        old_lp = distribution.log_prob(actions).sum(-1) + torch.tensor([-.7, 0., .7] * 6)
        old_v = reference.critic(critic).squeeze(-1) + torch.linspace(-.4, .4, 18)
    batch = (obs, critic, actions, old_lp, old_v, torch.randn(18), torch.linspace(-2, 2, 18))
    left_loss, _ = ppo_loss(actual, batch)
    right_loss, _ = ppo_loss(reference, batch)
    torch.testing.assert_close(left_loss, right_loss)
    left_loss.backward()
    right_loss.backward()
    left_norm = clip_grad_norm_npu(actual.parameters(), 1.)
    right_norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.)
    torch.testing.assert_close(left_norm, right_norm)
    for left, right in zip(actual.parameters(), reference.parameters()):
        torch.testing.assert_close(left.grad, right.grad, atol=1e-6, rtol=1e-4)
    torch.optim.Adam(actual.parameters(), lr=1e-3).step()
    torch.optim.Adam(reference.parameters(), lr=1e-3).step()
    for left, right in zip(actual.parameters(), reference.parameters()):
        torch.testing.assert_close(left, right, atol=1e-5, rtol=1e-4)
