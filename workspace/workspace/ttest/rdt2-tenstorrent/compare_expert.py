"""Compare the official CPU runner with the device sampler using masked synthetic KV."""

import json
from pathlib import Path

import torch
import ttnn
from models.rdt_runner import RDTRunner

from npu import ActionExpert, TensorOps
from policy import read_expert


def load_expert():
    folder = Path(__file__).parent / "checkpoints/fm"
    cfg, weights = read_expert(folder)
    cpu = RDTRunner(
        config=cfg,
        dtype=torch.float32,
        **{k: cfg[k] for k in ("action_dim", "pred_horizon", "state_dim", "act_pos_emb_config")},
    )
    cpu.load_state_dict(weights, strict=True)
    return cpu.eval(), cfg, weights


def compare(expected, actual, atol, rtol):
    assert actual.shape == expected.shape
    assert torch.isfinite(expected).all() and torch.isfinite(actual).all()
    diff = actual.float() - expected.float()
    metrics = {
        "shape": list(actual.shape),
        "max_abs": diff.abs().max().item(),
        "mae": diff.abs().mean().item(),
        "rmse": diff.square().mean().sqrt().item(),
        "pcc": torch.corrcoef(torch.stack([actual.flatten().float(), expected.flatten().float()]))[
            0, 1
        ].item(),
        "bitwise_equal": torch.equal(actual, expected),
        "atol": atol,
        "rtol": rtol,
    }
    print(json.dumps(metrics), flush=True)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    return metrics


@torch.inference_mode()
def main():
    torch.set_num_threads(8)
    cpu, cfg, weights = load_expert()
    rng = torch.Generator().manual_seed(123)
    state = torch.randn(1, 1, 20, generator=rng)
    noise = torch.randn(1, 24, 20, generator=rng)
    cache = [
        (torch.randn(1, 4, 37, 128, generator=rng), torch.randn(1, 4, 37, 128, generator=rng))
        for _ in cfg["selected_layers"]
    ]
    valid = torch.arange(37)[None] % 7 != 0
    expected = cpu.predict_action(
        state_tokens=state, noisy_action=noise, lang_kv_cache=cache, lang_attn_mask=valid
    )
    device = ttnn.open_device(device_id=0)
    try:
        ops = TensorOps(device)
        expert = ActionExpert(ops, weights, cfg)
        device_cache = [(ops.upload(k), ops.upload(v)) for k, v in cache]
        actual = expert.predict_action(state, noise, device_cache, valid)
        compare(expected, actual, atol=0.005, rtol=0.005)
    finally:
        ttnn.close_device(device)


if __name__ == "__main__":
    main()
