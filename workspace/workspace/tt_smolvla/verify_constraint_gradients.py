"""관절 손실과 손끝 손실이 각각 행동에 유한한 0이 아닌 기울기를 주는지 확인한다.

autograd에 연결한 궤적 VJP와, 원래 상태부터 독립적으로 재실행한 중앙 차분을 비교한다.
각 suite의 시연 한 구간을 점검하며, 작업 성공률은 측정하지 않는다.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from .runtime import ROOT

import numpy as np
import torch

from .constraints import ConstraintSimulator, trajectory_loss
from .data import LiberoData


def main():
    """각 suite에서 관절·손끝 손실을 따로 미분하고 독립 재실행 결과와 비교한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "outputs/verification_constraint_loss_gradients.json")
    args = parser.parse_args()
    suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    torch.set_num_threads(1)
    simulator = ConstraintSimulator(suites, epsilon=1e-4)
    results = []
    try:
        for suite in suites:
            raw = LiberoData(suite, task_ids=[0], seed=42).sample(1, 50, 10)
            actions = raw["action"][:, :10].clone()
            actions[:, :, :3] = (actions[:, :, :3] + torch.tensor([.02, -.01, .015])).clamp(-.95, .95)
            actions.requires_grad_()
            prediction = simulator.differentiable_trajectory(
                actions, raw["task_id"], raw["sim_state"], raw["suite"], raw["model_xml"])
            joint, eef, metrics = trajectory_loss(
                prediction, raw["joint_trajectory"], raw["eef_trajectory"],
                mask=~raw["action_is_pad"][:, :10])
            # 합산 손실만 확인하면 한쪽 기울기 누락을 놓칠 수 있어 두 손실을 따로 미분한다.
            gradients = [torch.autograd.grad(joint, actions, retain_graph=True)[0],
                         torch.autograd.grad(eef, actions)[0]]
            original = actions.detach().double().numpy()[0]
            valid = (~raw["action_is_pad"][0, :10]).numpy()[:, None]
            target = np.concatenate([raw["joint_trajectory"][0].numpy(),
                                     raw["eef_trajectory"][0].numpy()], axis=-1).astype(np.float64)

            def losses(action):
                # VJP가 재사용하는 중간 상태 캐시를 쓰지 않고,
                # 시연의 시작 상태부터 전체 행동을 다시 실행해 독립적으로 확인한다.
                """중간 상태 캐시 없이 시작 상태부터 전부 재실행해 두 물리 손실을 다시 구한다."""
                trajectory = simulator.trajectory(0, raw["sim_state"][0], action, suite)
                squared = (trajectory - target) ** 2
                return [float((squared[:, :7] * valid).sum() / (valid.sum() * 7) / .005**2),
                        float((squared[:, 7:] * valid).sum() / (valid.sum() * 3) / .001**2)]

            checks = {}
            for index, (name, gradient) in enumerate(zip(["joint", "end_effector"], gradients, strict=True)):
                if not torch.isfinite(gradient).all() or gradient.norm() <= 1e-8:
                    raise RuntimeError(f"{suite} {name} gradient is zero or nonfinite")
                # 가장 큰 기울기 좌표를 독립 중앙 차분과 비교해 신호가 확실한 곳을 점검한다.
                coordinate = tuple(int(x) for x in np.unravel_index(
                    int(gradient.abs().reshape(-1).argmax()), gradient.shape)[1:])
                plus, minus = original.copy(), original.copy()
                plus[coordinate] += simulator.epsilon
                minus[coordinate] -= simulator.epsilon
                numerical = (losses(plus)[index] - losses(minus)[index]) / (2 * simulator.epsilon)
                autograd = float(gradient[(0,) + coordinate])
                error, tolerance = abs(autograd - numerical), .02 + .01 * abs(numerical)
                if not np.isfinite(numerical) or error > tolerance:
                    raise RuntimeError(f"{suite} {name} VJP disagrees with full replay: "
                                       f"{autograd} vs {numerical}, tolerance {tolerance}")
                checks[name] = {"gradient_l2_norm": float(gradient.norm()), "coordinate": coordinate,
                                "autograd": autograd, "independent_full_trajectory_central_difference": numerical,
                                "absolute_error": error, "tolerance": tolerance, "passed": True}
            row = {"suite": suite, "task_id": 0, "demo": raw["demo"][0], "frame": int(raw["frame"][0]),
                   "horizon": 10, "epsilon": simulator.epsilon, "checks": checks, **metrics, "passed": True}
            results.append(row)
            print(json.dumps(row), flush=True)
        report = {"passed": True, "checked_utc": datetime.now(timezone.utc).isoformat(),
                  "scope": "Separate joint/EEF loss gradients on one recorded ten-action trajectory in each suite; "
                           "these checks do not measure policy success", "results": results}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    finally:
        simulator.close()


if __name__ == "__main__":
    main()
