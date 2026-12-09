"""학습 전 기본 점검: 시뮬레이션 기울기, NPU 선형층, 전체 모델 수치 비교.

같은 입력·잡음·시간값으로 CPU 기준 계산과 NPU 계산을 비교한다.
이 점검의 통과는 수치 비교 통과를 뜻하며, LIBERO 작업 성공을 뜻하지 않는다.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .constraints import ConstraintSimulator, trajectory_loss
from .data import BatchProcessor, LiberoData
from .model import load_policy
from .runtime import ROOT
from .tt_backend import TTBackend, TTLinear, install_ttnn


def main():
    """선택한 시뮬레이션·선형층·전체 정책 점검을 수행하고 결과를 기록한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/verification.json")
    parser.add_argument("--skip-policy", action="store_true")
    parser.add_argument("--skip-backend", action="store_true")
    parser.add_argument("--skip-constraints", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    report = {}
    data = LiberoData(task_ids=[0])
    raw = data.sample(1, 50)
    if not args.skip_constraints:
        # 1. 같은 상태를 복원하면 같은 물리 결과가 나오고 기울기도 맞는지 확인한다.
        simulator = ConstraintSimulator()
        try:
            action = raw["action"][:, 0].clone().requires_grad_()
            predicted = simulator.differentiable_step(action, raw["task_id"], raw["sim_state"])
            repeat = simulator.rollout(raw["task_id"][0], raw["sim_state"][0], action.detach()[0].numpy())
            error = float(np.max(np.abs(repeat - predicted.detach()[0].numpy())))
            if error > 1e-6:
                raise AssertionError(f"Simulator restoration is nondeterministic: {error}")
            joint, eef, metrics = trajectory_loss(predicted, raw["joint_target"], raw["eef_target"])
            (joint + eef).backward()
            if not torch.isfinite(action.grad).all():
                raise AssertionError("Nonfinite simulator gradients")
            # 행동을 정해진 방향으로 조금 바꿔 전체 물리 손실의 변화를 다시 계산한다.
            # 이 값과 역전파 기울기의 내적을 비교해 자동 미분 연결을 독립적으로 점검한다.
            direction = torch.tensor([[0.3, -0.4, 0.2, 0.1, -0.2, 0.5, 0.0]])
            losses = []
            epsilon = 0.01
            for sign in [1, -1]:
                p = simulator.rollout(raw["task_id"][0], raw["sim_state"][0],
                                      (action.detach() + sign * epsilon * direction)[0].numpy())
                jl, el, _ = trajectory_loss(torch.tensor(p[None], dtype=torch.float32),
                                             raw["joint_target"], raw["eef_target"])
                losses.append(float(jl + el))
            numerical = (losses[0] - losses[1]) / (2 * epsilon)
            analytical = float((action.grad * direction).sum())
            if abs(analytical - numerical) > 0.002 + 0.1 * abs(numerical):
                raise AssertionError(f"Physical gradient mismatch: {analytical} vs {numerical}")
            report["constraints"] = {**metrics, "repeat_max_error": error,
                                     "directional_gradient": analytical,
                                     "directional_finite_difference": numerical,
                                     "passed": True}
            print(json.dumps(report["constraints"]), flush=True)
        finally:
            simulator.close()
    if not args.skip_backend:
        # 2. 작은 선형층으로 NPU 출력과 입력·가중치 기울기를 CPU 기준에 대조한다.
        backend = TTBackend()
        try:
            linear = torch.nn.Linear(720, 960)
            npu = TTLinear(linear, backend)
            x = torch.randn(2, 50, 720, requires_grad=True)
            actual = npu(x)
            actual.square().mean().backward()
            input_grad, weight_grad = x.grad.clone(), linear.weight.grad.clone()
            x.grad = None
            linear.zero_grad()
            reference = linear(x)
            reference.square().mean().backward()
            torch.testing.assert_close(actual, reference, atol=0.01, rtol=0.02)
            torch.testing.assert_close(input_grad, x.grad, atol=1e-6, rtol=0.03)
            torch.testing.assert_close(weight_grad, linear.weight.grad, atol=1e-5, rtol=0.04)
            report["linear_forward_backward"] = {"forward_max_error": float((actual - reference).detach().abs().max()),
                                                 "input_gradient_max_error": float((input_grad - x.grad).abs().max()),
                                                 "weight_gradient_max_error": float((weight_grad - linear.weight.grad).abs().max()),
                                                 "backend": backend.statistics(), "passed": True}
            print(json.dumps(report["linear_forward_backward"]), flush=True)
        finally:
            backend.close()
    if not args.skip_policy:
        # 3. 전체 SmolVLA의 학습 손실과 생성 행동을 동일한 잡음으로 비교한다.
        policy = load_policy()
        policy.eval()
        processor = BatchProcessor(policy, data.statistics())
        batch = processor(raw)
        noise = torch.randn(1, 50, 32)
        timestep = torch.tensor([0.4])
        start = time.perf_counter()
        with torch.no_grad():
            reference, _ = policy(batch, noise=noise, time=timestep)
            reference_actions = policy.predict_action_chunk(batch, noise=noise)
        cpu_seconds = time.perf_counter() - start
        print(f"CPU model loss={float(reference)}, seconds={cpu_seconds}", flush=True)
        backend = TTBackend()
        try:
            replaced = install_ttnn(policy, backend)
            start = time.perf_counter()
            with torch.no_grad():
                actual, _ = policy(batch, noise=noise, time=timestep)
                actual_actions = policy.predict_action_chunk(batch, noise=noise)
            torch.testing.assert_close(actual, reference, atol=0.02, rtol=0.02)
            torch.testing.assert_close(actual_actions, reference_actions, atol=0.05, rtol=0.03)
            report["full_policy"] = {"cpu_loss": float(reference), "ttnn_loss": float(actual),
                                     "cpu_seconds": cpu_seconds, "ttnn_seconds": time.perf_counter() - start,
                                     "sampled_action_max_error": float((actual_actions - reference_actions).abs().max()),
                                     "sampled_action_rmse": float((actual_actions - reference_actions).square().mean().sqrt()),
                                     "converted_modules": len(replaced), "backend": backend.statistics(), "passed": True}
            print(json.dumps(report["full_policy"]), flush=True)
        finally:
            backend.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
