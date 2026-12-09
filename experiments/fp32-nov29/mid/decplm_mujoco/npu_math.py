"""NPU에서 PPO 확률·손실·기울기 합산을 FP32 덧셈으로 계산한다.

설치된 TT-XLA의 일반 reduction 대신 두 항씩 합산하는 트리를 사용한다.
역전파는 합의 미분인 broadcast를 직접 정의해 slice/pad 자동 미분을 피한다.
이 모듈에는 CPU로 텐서를 옮기거나 NumPy로 계산하는 경로가 없다.
"""
import math

import torch

from .backend import pairwise_mm


class _Sum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, dim, keepdim):
        ctx.shape, ctx.dim, ctx.keepdim = value.shape, dim, keepdim
        if dim is None:
            value = value.reshape(-1)
            dim = 0
        dim %= value.ndim
        order = [i for i in range(value.ndim) if i != dim] + [dim]
        value = value.permute(order)
        size = value.shape[-1]
        if size == 0:
            raise ValueError('Cannot reduce an empty NPU tensor')
        # 타일 경계가 작은 1차원 pad/view의 컴파일러 문제를 피하도록
        # 검증한 [행, 합산축, 출력열] 행렬 경로에서 1 벡터와 곱한다.
        rows = value.reshape(-1, size)
        while rows.shape[-1] > 32:
            width = rows.shape[-1]
            blocks = (width + 31) // 32
            padded = torch.nn.functional.pad(rows, (0, blocks * 32 - width))
            parts = padded.reshape(-1, 32)
            ones = torch.ones(32, 1, device=value.device, dtype=value.dtype)
            rows = pairwise_mm(parts, ones).reshape(rows.shape[0], blocks)
        ones = torch.ones(rows.shape[-1], 1, device=value.device, dtype=value.dtype)
        result = pairwise_mm(rows, ones).reshape(value.shape[:-1])
        if ctx.dim is None and keepdim:
            return result.reshape((1,) * len(ctx.shape))
        return result.unsqueeze(dim) if keepdim else result

    @staticmethod
    def backward(ctx, gradient):
        if ctx.dim is not None and not ctx.keepdim:
            gradient = gradient.unsqueeze(ctx.dim)
        return gradient.expand(ctx.shape), None, None


def sum_fp32(value, dim=None, keepdim=False):
    """두 항씩 더해 입력과 같은 NPU에서 합계와 그 기울기를 계산한다."""
    return _Sum.apply(value, dim, keepdim)


def mean_fp32(value):
    """일반 reduce_mean을 거치지 않고 전체 원소의 FP32 평균을 구한다."""
    return sum_fp32(value) / value.numel()


class _GaussianStatistics(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mean, std, actions):
        ctx.save_for_backward(mean, std, actions)
        log_std = torch.log(std)
        delta = actions - mean
        # 제곱도 FP32 곱셈으로 명시해 사용할 연산을 분명하게 한다.
        variance = std * std
        logprob = -(delta * delta) / (2 * variance) - log_std - .5 * math.log(2 * math.pi)
        entropy = (.5 + .5 * math.log(2 * math.pi) + log_std).expand_as(mean)
        return sum_fp32(logprob, -1), sum_fp32(entropy, -1)

    @staticmethod
    def backward(ctx, log_gradient, entropy_gradient):
        mean, std, actions = ctx.saved_tensors
        delta = actions - mean
        # 원본 Normal.log_prob의 나눗셈 → 제곱 미분 순서를 유지한다.
        # 수식의 임의 재배열로 생기는 FP32 반올림 차이를 줄인다.
        variance = std * std
        quotient_gradient = -log_gradient.unsqueeze(-1) / (2 * variance)
        mean_gradient = -(quotient_gradient * 2 * delta)
        std_gradient = log_gradient.unsqueeze(-1) * ((delta * delta) / variance - 1) / std
        std_gradient = std_gradient + entropy_gradient.unsqueeze(-1) / std
        # std는 모든 배치가 공유한다. expand의 자동 backward가 사용하는
        # 일반 reduction 대신 배치 기여도 역시 명시적인 FP32 합산으로 모은다.
        while std_gradient.ndim > std.ndim:
            std_gradient = sum_fp32(std_gradient, 0)
        for dim, size in enumerate(std.shape):
            if size == 1 and std_gradient.shape[dim] != 1:
                std_gradient = sum_fp32(std_gradient, dim, True)
        return mean_gradient, std_gradient, -mean_gradient


def gaussian_statistics(mean, std, actions):
    """독립 Gaussian 확률 및 공유 표준편차의 기울기까지 NPU에서 계산한다."""
    return _GaussianStatistics.apply(mean, std, actions)


@torch.no_grad()
def clip_grad_norm_npu(parameters, max_norm, sync=None):
    """기울기 norm과 clipping을 모두 현재 NPU에서 계산한다."""
    gradients = [p.grad for p in parameters if p.grad is not None]
    if not gradients:
        raise ValueError('No NPU gradients to clip')
    # 먼저 하나의 FP32 벡터로 모아 같은 커널 형태에서 제곱한다.
    flat = torch.cat([g.reshape(-1) for g in gradients])
    squares = flat * flat
    norm = torch.sqrt(sum_fp32(squares))
    # 읽기용 norm과 기울기의 제자리 갱신을 서로 다른 장치 실행 구간으로 나눈다.
    if sync is not None:
        sync()
    scale = (max_norm / (norm + 1e-6)).clamp(max=1.)
    for gradient in gradients:
        gradient.mul_(scale)
    return norm
