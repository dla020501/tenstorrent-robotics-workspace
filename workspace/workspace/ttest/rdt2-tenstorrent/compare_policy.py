"""End-to-end parity on reproducible stereo RGB observations."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
import ttnn
from models.normalizer import LinearNormalizer
from PIL import Image, ImageDraw

from compare_expert import compare, load_expert
from policy import RDT2FM
from vlm import prepare_observation


def observation(seed, size):
    rng = np.random.default_rng(seed)
    texture = rng.integers(50, 140, size=(size, size, 3), dtype=np.uint8)
    images = []
    for disparity in (0, size // 12):
        image = Image.fromarray(np.roll(texture, disparity, axis=1))
        x, y = size // 3 + disparity, size // 2
        draw = ImageDraw.Draw(image)
        draw.rectangle((x, y, x + size // 5, y + size // 5), fill=(224, 80, 35))
        images.append(image)
    return images


@torch.inference_mode()
def main():
    torch.set_num_threads(12)
    expert, cfg, _ = load_expert()
    normalizer = LinearNormalizer.load(str(Path(__file__).parent / "checkpoints/normalizer.pt"))["action"]
    device = ttnn.open_device(device_id=0)
    results = []
    rows = []
    try:
        policy = RDT2FM(device, Path(__file__).parent / "checkpoints")
        for seed, size, instruction in [
            (123, 112, "Pick up the orange block."),
            (456, 384, "Move the block to the left."),
        ]:
            left, right = observation(seed, size)
            rng = torch.Generator().manual_seed(seed)
            state = torch.randn(1, 1, cfg["state_dim"], generator=rng)
            noise = torch.randn(1, cfg["pred_horizon"], cfg["action_dim"], generator=rng)
            inputs = prepare_observation(policy.processor, left, right, instruction)
            ref = policy.encoder.qwen(**inputs, use_cache=True)
            cache = [ref.past_key_values[i] for i in cfg["selected_layers"]]
            normalized = expert.predict_action(
                state_tokens=state,
                noisy_action=noise,
                lang_kv_cache=cache,
                lang_attn_mask=inputs.attention_mask.bool(),
            )
            expected = normalizer.unnormalize(normalized)[0]
            actual = policy.predict_action(left, right, instruction, state, noise)
            print(f"End-to-end seed {seed}, {size} px per view", flush=True)
            metrics = compare(expected, actual, atol=0.005, rtol=0.005)
            results.append(dict(seed=seed, view_size=size, tokens=inputs.input_ids.shape[1], **metrics))
            for step, channel in np.ndindex(*expected.shape):
                cpu_value = expected[step, channel].item()
                npu_value = actual[step, channel].item()
                rows.append((seed, step, channel, cpu_value, npu_value, npu_value - cpu_value))
        output = Path(__file__).parent / "results"
        output.mkdir(exist_ok=True)
        (output / "parity.json").write_text(json.dumps(results, indent=2) + "\n")
        with (output / "actions.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["seed", "step", "channel", "cpu", "npu", "npu_minus_cpu"])
            writer.writerows(rows)
        print(json.dumps(results, indent=2))
    finally:
        ttnn.close_device(device)


if __name__ == "__main__":
    main()
