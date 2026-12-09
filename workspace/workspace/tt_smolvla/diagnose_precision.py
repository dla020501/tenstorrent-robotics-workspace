"""CPU 기준 결과와 NPU 결과를 비교해 영상 인코더의 수치 오차 위치를 찾는다.

FP32 CPU, 영상 어텐션에 BF16을 쓴 CPU, TT-NN 실행을 같은 입력으로 비교한다.
영상 특징뿐 아니라 전체 학습 손실과 예측 행동도 확인한다.
이 결과는 수치 정확도 진단이며 로봇 작업 성공률을 의미하지 않는다.
"""
import argparse
import json
import time
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from torch.nn import functional as F

from .data import BatchProcessor, LiberoData
from .model import load_policy
from .tt_backend import TTBackend, install_ttnn


def errors(actual, reference):
    """두 텐서 사이의 최대 절대 오차와 평균 제곱근 오차(RMSE)를 구한다."""
    delta = (actual - reference).float()
    return {"max_error": float(delta.abs().max()),
            "rmse": float(delta.square().mean().sqrt())}


def quantized_attention(module, hidden_states, attention_mask=None, **kwargs):
    """CPU에서 Q/K/V를 BF16으로 계산해 정밀도 감소 자체의 영향을 분리한다."""
    shape = hidden_states.shape[:-1]
    head_shape = (*shape, -1, module.head_dim)
    q, k, v = [projection(hidden_states).view(head_shape).transpose(1, 2).bfloat16()
               for projection in [module.q_proj, module.k_proj, module.v_proj]]
    output = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask,
                                          dropout_p=0.0, scale=module.scale)
    return module.out_proj(output.float().transpose(1, 2).reshape(*shape, -1)), None


def main():
    """동일 입력의 중간층·영상 특징·손실·행동을 세 실행 방식에서 비교해 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device-ids", type=int, nargs="+", default=[0])
    parser.add_argument("--output", type=Path, default=Path("outputs/precision_diagnostics.json"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    generation = (args.checkpoint / "latest").resolve()
    policy = load_policy(generation / "pretrained_model")
    policy.eval()
    data = LiberoData(["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    raw = data.sample(32, 50)
    indices = [0, 1, 2, 3, 28, 29, 30, 31]
    raw = {key: value[indices] if isinstance(value, (torch.Tensor, np.ndarray))
           else [value[index] for index in indices] for key, value in raw.items()}
    processor = BatchProcessor(policy, json.loads((args.checkpoint / "stats.json").read_text()))
    batch = processor(raw)
    images, _ = policy.prepare_images(batch)
    expert = policy.model.vlm_with_expert
    vision = expert.get_vlm_model().vision_model
    stages = {"patch": vision.embeddings, **{f"layer_{index}": layer
              for index, layer in enumerate(vision.encoder.layers)}, "post_norm": vision.post_layernorm}
    captured = {}
    hooks = []

    def capture(name):
        """이름을 지정한 중간층의 출력을 수집하는 hook 함수를 만든다."""
        def callback(_module, _inputs, output):
            """모델 실행 직후 중간 출력을 복사해 다음 실행에서도 비교할 수 있게 보관한다."""
            captured[name] = (output[0] if isinstance(output, tuple) else output).detach().clone()
        return callback

    for name, module in stages.items():
        # hook은 모델 내부 계산을 바꾸지 않고 층별 출력을 관찰하는 용도이다.
        hooks.append(module.register_forward_hook(capture(name)))
    original_attention = [(layer.self_attn, layer.self_attn.forward) for layer in vision.encoder.layers]
    noise = torch.randn(32, 50, 32)[indices]
    timestep = torch.full((len(indices),), 0.4)
    with torch.no_grad():
        # 먼저 FP32 CPU 기준값을 구하고, 같은 잡음·시간값으로 다른 경로를 비교한다.
        golden_image = expert.embed_image(images[0])
        golden_stages = dict(captured)
        golden_loss, _ = policy(batch, noise=noise, time=timestep)
        golden_actions = policy.predict_action_chunk(batch, noise=noise)
        for module, _ in original_attention:
            module.forward = MethodType(quantized_attention, module)
        # NPU 없이도 BF16으로 바꾸면 생기는 오차를 측정해 원인을 구분한다.
        mixed_image = expert.embed_image(images[0])
        mixed_stages = dict(captured)
        mixed_loss, _ = policy(batch, noise=noise, time=timestep)
        mixed_actions = policy.predict_action_chunk(batch, noise=noise)
        for module, original in original_attention:
            module.forward = original
    backend = TTBackend(device_ids=args.device_ids)
    try:
        install_ttnn(policy, backend)
        start = time.perf_counter()
        with torch.no_grad():
            actual_image = expert.embed_image(images[0])
            actual_stages = dict(captured)
            actual_loss, _ = policy(batch, noise=noise, time=timestep)
            actual_actions = policy.predict_action_chunk(batch, noise=noise)
        report = {"checkpoint_generation": str(generation), "source_batch_indices": indices,
                  "cpu_fp32_loss": float(golden_loss), "cpu_mixed_loss": float(mixed_loss),
                  "ttnn_loss": float(actual_loss), "npu_seconds": time.perf_counter() - start,
                  "image_npu_vs_fp32": errors(actual_image, golden_image),
                  "image_npu_vs_mixed": errors(actual_image, mixed_image),
                  "image_mixed_vs_fp32": errors(mixed_image, golden_image),
                  "actions_npu_vs_fp32": errors(actual_actions, golden_actions),
                  "actions_npu_vs_mixed": errors(actual_actions, mixed_actions),
                  "stages": {name: {"npu_vs_fp32": errors(actual_stages[name], golden_stages[name]),
                                    "npu_vs_mixed": errors(actual_stages[name], mixed_stages[name])}
                             for name in stages}, "backend": backend.statistics()}
        for reference, name in [(golden_actions, "actions_close_to_fp32"), (mixed_actions, "actions_close_to_mixed")]:
            try:
                torch.testing.assert_close(actual_actions, reference, atol=0.05, rtol=0.03)
                report[name] = True
            except AssertionError:
                report[name] = False
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)
    finally:
        for hook in hooks:
            hook.remove()
        backend.close()


if __name__ == "__main__":
    main()
