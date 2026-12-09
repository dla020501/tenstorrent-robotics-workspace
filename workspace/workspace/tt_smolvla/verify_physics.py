"""직렬 실행과 CPU 병렬 실행의 전체 궤적 및 행동 기울기가 일치하는지 확인한다.

VJP는 출력 쪽 손실 기울기를 입력 행동 쪽으로 전달하는 계산이다.
같은 시연 상태와 행동을 두 실행 방식에 넣고 예측 상태·VJP를 비교한다.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from .constraints import ConstraintSimulator, trajectory_loss
from .data import LiberoData
from .runtime import ROOT


def main():
    """각 suite에서 같은 행동 궤적을 직렬·병렬로 실행해 상태와 기울기를 대조한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/verification_physics_workers.json")
    args = parser.parse_args()
    serial = ConstraintSimulator(args.suites)
    parallel = ConstraintSimulator(args.suites, workers=args.workers)
    rows = []
    try:
        for suite in args.suites:
            raw = LiberoData(suite, task_ids=[0]).sample(1, 50, args.horizon)
            original = raw["action"][:, :args.horizon]
            gradients, predictions, elapsed = [], [], []
            for simulator in [serial, parallel]:
                # 같은 행동에서 각각 새 계산 그래프를 만들어 기울기가 섞이지 않게 한다.
                action = original.clone().requires_grad_()
                tick = time.perf_counter()
                predicted = simulator.differentiable_trajectory(action, raw["task_id"], raw["sim_state"], raw["suite"], raw["model_xml"])
                joint, eef, metrics = trajectory_loss(predicted, raw["joint_trajectory"], raw["eef_trajectory"],
                                                      mask=~raw["action_is_pad"][:, :args.horizon])
                (joint + eef).backward()
                predictions.append(predicted.detach())
                gradients.append(action.grad)
                elapsed.append(time.perf_counter() - tick)
            torch.testing.assert_close(predictions[1], predictions[0], atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(gradients[1], gradients[0], atol=1e-5, rtol=0.005)
            row = {"suite": suite, "horizon": args.horizon, "workers": args.workers,
                   "serial_seconds": elapsed[0], "parallel_seconds": elapsed[1],
                   "gradient_max_difference": float((gradients[1] - gradients[0]).abs().max()),
                   **metrics, "passed": True}
            rows.append(row)
            print(json.dumps(row), flush=True)
        args.output.write_text(json.dumps(rows, indent=2))
    finally:
        parallel.close()
        serial.close()


if __name__ == "__main__":
    main()
