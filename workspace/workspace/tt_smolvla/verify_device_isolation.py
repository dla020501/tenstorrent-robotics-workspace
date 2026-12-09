"""지정한 NPU만 열렸는지 확인하고 여러 칩의 순전파·역전파를 CPU와 비교한다.

요청한 칩 개수만 확인하지 않고, /proc/self/fd에서 실제 열린 장치 파일도 검사한다.
"""
import argparse
import json
import os
from pathlib import Path

import torch

from .runtime import ROOT
from .tt_backend import TTBackend, TTLinear


def main():
    """실제 열린 NPU 목록을 확인하고 선형층 출력·입력 기울기·가중치 기울기를 비교한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device-ids", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--expected-open-device-ids", type=int, nargs="+")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/verification_device_isolation.json")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    backend = TTBackend(device_ids=args.device_ids)
    try:
        opened = set()
        # 환경 변수 설정만 믿지 않고 실제 열린 장치 파일에서 칩 번호를 수집한다.
        for descriptor in Path("/proc/self/fd").iterdir():
            try:
                target = os.readlink(descriptor)
            except FileNotFoundError:
                continue
            if target.startswith("/dev/tenstorrent/"):
                opened.add(int(Path(target).name))
        expected = set(args.expected_open_device_ids or args.device_ids)
        if opened != expected:
            raise AssertionError(f"Unexpected NPU ownership: {sorted(opened)}")
        linear = torch.nn.Linear(720, 960)
        accelerated = TTLinear(linear, backend)
        x = torch.randn(len(args.device_ids) * 2, 50, 720, requires_grad=True)
        actual = accelerated(x)
        actual.square().mean().backward()
        dx, dw = x.grad.clone(), linear.weight.grad.clone()
        x.grad = None
        linear.zero_grad()
        reference = linear(x)
        reference.square().mean().backward()
        torch.testing.assert_close(actual, reference, atol=0.01, rtol=0.02)
        torch.testing.assert_close(dx, x.grad, atol=1e-6, rtol=0.03)
        torch.testing.assert_close(dw, linear.weight.grad, atol=1e-5, rtol=0.04)
        report = {"passed": True, "opened_device_ids": sorted(opened),
                  "forward_max_error": float((actual - reference).detach().abs().max()),
                  "input_gradient_max_error": float((dx - x.grad).abs().max()),
                  "weight_gradient_max_error": float((dw - linear.weight.grad).abs().max()),
                  "backend": backend.statistics()}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
