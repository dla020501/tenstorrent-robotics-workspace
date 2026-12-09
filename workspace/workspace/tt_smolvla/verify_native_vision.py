"""실제 영상으로 CPU·기본 하이브리드·실험용 NPU 영상 경로의 결과를 비교한다.

영상 특징, 전체 모델 손실, 예측 행동이 허용 오차 안인지 순서대로 확인한다.
기본 하이브리드 단계에서 실패하면 실험용 경로를 실행하기 전에 중단된다.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from .data import BatchProcessor, LiberoData
from .model import load_policy, parameter_digest
from .native_vision import install_native_vision
from .runtime import ROOT
from .tt_backend import TTBackend, install_ttnn


def main():
    """세 실행 경로를 순서대로 비교하며 수치 오차와 동결 가중치 동일성을 검사한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device-ids", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/verification_native_vision.json")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    policy = load_policy(args.checkpoint / "pretrained_model" if args.checkpoint else None)
    policy.eval()
    if args.checkpoint:
        stats = json.loads((args.checkpoint / "stats.json").read_text())
    else:
        stats = LiberoData().statistics()
    data = LiberoData(["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    raw = data.sample(args.batch_size, 50)
    processor = BatchProcessor(policy, stats)
    batch = processor(raw)
    images, _ = policy.prepare_images(batch)
    expert = policy.model.vlm_with_expert
    before = parameter_digest(expert.vlm)
    noise = torch.randn(args.batch_size, 50, 32)
    timestep = torch.full((args.batch_size,), 0.4)
    with torch.no_grad():
        # 기준값은 NPU 실행 경로를 연결하기 전 CPU 모델에서 구한다.
        golden_images = [expert.embed_image(image) for image in images]
        golden_loss, _ = policy(batch, noise=noise, time=timestep)
        golden_actions = policy.predict_action_chunk(batch, noise=noise)
    backend = TTBackend(device_ids=args.device_ids)
    try:
        install_ttnn(policy, backend)
        start = time.perf_counter()
        with torch.no_grad():
            hybrid_images = [expert.embed_image(image) for image in images]
            hybrid_loss, _ = policy(batch, noise=noise, time=timestep)
            hybrid_actions = policy.predict_action_chunk(batch, noise=noise)
        hybrid_seconds = time.perf_counter() - start
        for actual, golden in zip(hybrid_images, golden_images, strict=True):
            torch.testing.assert_close(actual, golden, atol=0.08, rtol=0.03)
        torch.testing.assert_close(hybrid_loss, golden_loss, atol=0.02, rtol=0.02)
        torch.testing.assert_close(hybrid_actions, golden_actions, atol=0.05, rtol=0.03)
        # 기본 경로가 먼저 통과해야 실험용 영상 인코더의 추가 오차를 확인할 수 있다.
        install_native_vision(policy, backend)
        start = time.perf_counter()
        with torch.no_grad():
            actual_images = [expert.embed_image(image) for image in images]
            actual_loss, _ = policy(batch, noise=noise, time=timestep)
            actual_actions = policy.predict_action_chunk(batch, noise=noise)
        native_seconds = time.perf_counter() - start
        image_metrics = []
        for actual, golden in zip(actual_images, golden_images, strict=True):
            torch.testing.assert_close(actual, golden, atol=0.08, rtol=0.03)
            image_metrics.append({"max_error": float((actual - golden).abs().max()),
                                  "rmse": float((actual - golden).square().mean().sqrt())})
        torch.testing.assert_close(actual_loss, golden_loss, atol=0.02, rtol=0.02)
        torch.testing.assert_close(actual_actions, golden_actions, atol=0.05, rtol=0.03)
        if before != parameter_digest(expert.vlm):
            raise RuntimeError("Native execution changed frozen weights")
        report = {"passed": True, "images": image_metrics, "cpu_loss": float(golden_loss),
                  "native_loss": float(actual_loss), "action_max_error": float((actual_actions - golden_actions).abs().max()),
                  "action_rmse": float((actual_actions - golden_actions).square().mean().sqrt()),
                  "hybrid_seconds": hybrid_seconds, "native_seconds": native_seconds,
                  "measurement_includes_vision_initialization": True,
                  "backend": backend.statistics(),
                  "vlm_unchanged": True, "batch_size": args.batch_size}
        args.output.write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
