"""Recompute historical port errors from locally generated actions and pinned public references."""

import argparse
import hashlib
import io
import json
import tempfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def public_bytes(file):
    with urlopen(file["url"], timeout=60) as response:
        contents = response.read()
    if hashlib.sha256(contents).hexdigest() != file["sha256"]:
        raise ValueError(f"Reference checksum differs: {file['url']}")
    return contents


def position_difference_mm(first, second):
    # Each arm has 3 position coordinates, 6 rotation coordinates and 1 gripper width.
    positions = [0, 1, 2, 10, 11, 12]
    return 1000 * np.abs(first.astype(float)[:, positions] - second[:, positions]).max()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    archive = json.loads((REPORTS / "changh95-comparison.json").read_text())
    references = archive["check_command_external_inputs"]
    local = REPORTS / "changh95-local-actions.npz"
    if (
        hashlib.sha256(local.read_bytes()).hexdigest()
        != archive["local_output_archive_sha256"]
    ):
        raise ValueError("Local action archive checksum differs")
    with np.load(local, allow_pickle=False) as outputs:
        demo = json.loads(public_bytes(references["gr00t"]))
        gold = np.concatenate(
            [demo["actions"][k] for k in demo["action_groups"]], axis=1
        )
        gr00t = float(np.abs(outputs["groot"] - gold).max())
        np.testing.assert_equal(
            gr00t,
            archive["gr00t_n15"][
                "local_demo_cpu_fp32_vs_published_nvidia_fp32_max_abs_rad"
            ],
        )

        pi05 = {}
        for name, expected in archive["pi05"]["variants"].items():
            with np.load(
                io.BytesIO(public_bytes(references[name])), allow_pickle=False
            ) as device:
                np.testing.assert_array_equal(
                    device["episode_key"], outputs["pi05_episode_keys"]
                )
                np.testing.assert_array_equal(
                    device["noise_seed"], outputs["pi05_noise_seeds"]
                )
                cpu = outputs["pi05"].astype(float)
                npu = device["norm"][:, :, :7].astype(float)
            if cpu.shape != npu.shape:
                raise ValueError("Action shapes differ")
            err = float(np.abs(cpu - npu).max())
            pcc = float(
                np.mean(
                    [np.corrcoef(a.ravel(), b.ravel())[0, 1] for a, b in zip(cpu, npu)]
                )
            )
            np.testing.assert_allclose(
                pcc,
                expected["mean_per_observation_PCC_first_7_normalized_action_channels"],
                atol=1e-12,
                rtol=0,
            )
            np.testing.assert_equal(
                err, expected["max_abs_first_7_normalized_action_channels"]
            )
            pi05[name] = {
                "observations": len(npu),
                "mean_pcc": pcc,
                "max_abs_normalized_action": err,
            }

        gold = np.asarray(json.loads(public_bytes(references["rdt2"]))["actions"])
        rdt2 = {
            name: float(position_difference_mm(outputs["rdt2_" + name], gold))
            for name in ("worker", "ttnn", "ours")
        }
        for name, value in rdt2.items():
            np.testing.assert_allclose(
                value,
                archive["rdt2_fm"]["vs_sample_reference_mm"][name],
                atol=1e-10,
                rtol=0,
            )
        direct = float(
            position_difference_mm(outputs["rdt2_worker"], outputs["rdt2_ours"])
        )
        np.testing.assert_equal(
            direct, archive["rdt2_fm"]["public_worker_vs_our_TTML_mm"]
        )
    result = {
        "gr00t_demo_cpu_max_abs_rad": gr00t,
        "pi05": pi05,
        "rdt2_max_abs_position_vs_reference_mm": rdt2,
        "rdt2_public_worker_vs_our_port_max_abs_position_mm": direct,
    }
    out = args.out or Path(tempfile.mkdtemp(prefix="changh95-check-", dir=Path.cwd()))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), "\nOutputs:", out)


if __name__ == "__main__":
    main()
