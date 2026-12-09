"""Replay each recorded NPU observation through the bundle's FP32 CPU reference."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/workspace/vla-jepa-base-p150/code")
from tt_vla_jepa.api import VLAJEPA, resolve_tokenizer_dir
from tt_vla_jepa.reference.pipeline import VLAJEPAReference


def main():
    torch.set_num_threads(8)
    root = Path(__file__).resolve().parent
    weights = "/data/s2/minseok/vla-jepa/VLA-JEPA-LIBERO-735d9f69"
    model = VLAJEPAReference("libero", ckpt_dir=weights, qwen_dir=str(resolve_tokenizer_dir()))
    records = []
    episodes = [json.loads(line) for line in (root / "results/episodes.jsonl").read_text().splitlines()]
    for episode in episodes:
        name = f"{episode['suite']}_t{episode['task_id']:02d}_e{episode['episode']:02d}"
        for call in range(episode["n_calls"]):
            path = root / "results/obs_dumps" / f"{name}_c{call:03d}.npz"
            with np.load(path, allow_pickle=False) as obs:
                out = model([obs["image"], obs["image2"]], str(obs["instruction"]), torch.tensor(obs["state"].tolist()),
                            VLAJEPA.make_noise(int(obs["seed"])))
                cpu = out["actions_norm"].reshape(7, 7).numpy()
                npu = obs["normalized"]
                error = np.abs(cpu - npu)
                gripper = out["actions"].reshape(7, 7).numpy()[:, 6]
                records.append({"suite": episode["suite"], "call": call, "step": int(obs["step"]),
                                "pcc": float(np.corrcoef(cpu.flatten(), npu.flatten())[0, 1]),
                                "mae": float(error.mean()), "max_abs": float(error.max()),
                                "gripper_mismatches": int(np.count_nonzero(gripper != obs["package_actions"][:, 6]))})
        print(name, episode["n_calls"], flush=True)
    pcc = [r["pcc"] for r in records]
    stats = {"calls": len(records), "pcc_min": min(pcc), "pcc_median": float(np.median(pcc)),
             "mae": float(np.mean([r["mae"] for r in records])), "max_abs": max(r["max_abs"] for r in records),
             "gripper_total": 7 * len(records), "gripper_mismatches": sum(r["gripper_mismatches"] for r in records)}
    (root / "same-input-comparison.json").write_text(json.dumps({"summary": stats, "calls": records}, indent=2))
    print(stats)


if __name__ == "__main__":
    main()
