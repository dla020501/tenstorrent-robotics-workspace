"""Replay saved actions or train the diffusion readout and run a fresh closed-loop PushT episode."""

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import gym_pusht  # noqa: F401 - registers PushT-v0
import gymnasium as gym
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "experiments/fp32-nov29/tasks"
sys.path.insert(0, str(TASKS))
from capture_video import Recorder

IMAGE = "observation.image"
MODEL_REV = "84a7c23178445c6bbf7e1a884ff497017910f653"
DATA_REV = "6e1d9c95aaf8abb19342e723935b6af7c54b5903"
STATE = "observation.state"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def train_readout():
    import av
    import pyarrow.parquet as pq
    import torch
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from policy_assets import asset, load_policy

    torch.set_num_threads(4)
    torch.manual_seed(31)
    policy = load_policy(
        "lerobot/diffusion_pusht",
        MODEL_REV,
        "d391a7bf488accd1c26b2043482f0060b0855b1ec236f3d7358486918472c0a5",
        "995d14d35db57d95c35ad9704c3d79c8612b7bc45f3877e5c46c2cdc516856a8",
        DiffusionConfig,
        DiffusionPolicy,
    )
    cfg = policy.config
    policy.requires_grad_(False)
    head = policy.diffusion.unet.final_conv[-1]
    head.requires_grad_(True)
    opt = torch.optim.SGD(head.parameters(), lr=1e-4)
    demo = "lerobot/pusht"
    table = pq.read_table(
        asset(
            demo,
            DATA_REV,
            "data/chunk-000/episode_000000.parquet",
            "8a9de30f12d48541fc17b2f8536f3e03568b3bad40a2a52166f94630b739929f",
            "dataset",
        )
    )
    video = asset(
        demo,
        DATA_REV,
        "videos/chunk-000/observation.image/episode_000000.mp4",
        "4fdd49a84b749d0853e33366437e26fe184140b413dd23d2576fe1a83c0d40b9",
        "dataset",
    )
    with av.open(str(video)) as container:
        frames = []
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
            if len(frames) == 40:
                break
    losses = []
    for i, start in enumerate((19, 38)):
        images = (
            torch.from_numpy(np.stack(frames[start : start + 2]))
            .permute(0, 3, 1, 2)
            .float()
            / 255
        )
        sample = {
            IMAGE: images[None],
            STATE: torch.tensor(
                table[STATE][start : start + 2].to_pylist(), dtype=torch.float32
            )[None],
            "action": torch.tensor(
                table["action"][start : start + cfg.horizon].to_pylist(),
                dtype=torch.float32,
            )[None],
            "action_is_pad": torch.zeros(1, cfg.horizon, dtype=torch.bool),
        }
        torch.manual_seed(101 + i)
        policy.train()
        for layer in policy.modules():
            if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
                layer.eval()
        opt.zero_grad(set_to_none=True)
        loss = policy(sample)[0]
        losses.append(loss.item())
        loss.backward()
        opt.step()
    head_sha = digest(
        head.weight.detach().numpy().tobytes() + head.bias.detach().numpy().tobytes()
    )
    return policy, losses, head_sha


def port_readout(policy, out, selector, node):
    import torch

    sys.path.insert(0, str(ROOT / "workspace/workspace"))
    from vector_backend import TTBackend, TTLinear

    os.environ.update(
        FP32_RUN=str(out.resolve()),
        TT_VISIBLE_DEVICES=str(selector),
        TT_METAL_VISIBLE_DEVICES=str(selector),
        EXPECTED_TT_NODE=str(node),
        EXPECTED_TT_WIDTH="8",
    )
    backend = TTBackend()
    head = policy.diffusion.unet.final_conv[-1]
    dense = torch.nn.Linear(head.in_channels, head.out_channels)
    dense.weight = torch.nn.Parameter(head.weight[:, :, 0].detach().clone())
    dense.bias = torch.nn.Parameter(head.bias.detach().clone())

    class Pointwise(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = TTLinear(dense, backend)

        def forward(self, x):
            return self.linear(x.transpose(1, 2)).transpose(1, 2)

    policy.diffusion.unet.final_conv[-1] = Pointwise()
    return backend


def run(args, out, reference):
    policy = backend = None
    report = {
        "mode": args.mode,
        "arm": args.arm,
        "simulator_seed": 42,
        "policy_seed": 31,
    }
    if args.mode == "policy":
        import torch

        policy, losses, head_sha = train_readout()
        report.update(
            cpu_training_losses=losses,
            shared_head_sha256=head_sha,
            same_head=head_sha == reference["shared_head_sha256"],
        )
        if args.arm == "port":
            backend = port_readout(policy, out, args.selector, args.node)
        policy.eval()
        policy.reset()
        torch.manual_seed(31)
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos")
    actions = []
    peak = 0.0
    rec = Recorder(out / "rollout.mp4", 10)
    try:
        obs, _ = env.reset(seed=42)
        init = digest(obs["pixels"].tobytes() + obs["agent_pos"].tobytes())
        report.update(
            init_observation_sha256=init,
            same_initial_observation=init == reference["init_observation_sha256"],
        )
        limit = len(reference["actions"]) if args.mode == "replay" else 300
        for n in range(limit):
            if n % 2 == 0:
                rec.write(
                    env.unwrapped._get_img(
                        env.unwrapped._draw(), 384, 384, render_action=False
                    )
                )
            if policy is None:
                action = np.asarray(reference["actions"][n], dtype=np.float32)
            else:
                inputs = {
                    IMAGE: torch.from_numpy(obs["pixels"].copy())
                    .permute(2, 0, 1)[None]
                    .float()
                    / 255,
                    STATE: torch.tensor(obs["agent_pos"][None], dtype=torch.float32),
                }
                with torch.no_grad():
                    action = policy.select_action(inputs)[0].numpy()
                if backend is not None and n == 0:
                    sys.path.insert(
                        0, str(ROOT / "experiments/port-nov30/device-only-kernels")
                    )
                    from linkcheck import check

                    report["pcie"] = check(backend.proc.pid)
            actions.append(action.tolist())
            obs, reward, term, trunc, info = env.step(action)
            peak = max(peak, float(reward))
            if term or trunc:
                break
        rec.write(
            env.unwrapped._get_img(env.unwrapped._draw(), 384, 384, render_action=False)
        )
        success = bool(term and info.get("is_success", True))
        action_sha = digest(np.asarray(actions, dtype="<f4").tobytes())
        report.update(
            steps=len(actions),
            success=success,
            terminated=bool(term),
            truncated=bool(trunc),
            peak_reward=peak,
            action_sha256=action_sha,
            same_actions=action_sha == reference["action_sha256"],
            same_outcome=(len(actions), success, peak)
            == (reference["steps"], reference["success"], reference["peak_reward"]),
        )
        if backend is not None:
            report["npu_calls"] = dict(backend.counts)
            report["worker"] = json.loads((out / "worker.json").read_text())
            if not backend.counts["forward"] or report["worker"]["fallback"]:
                raise RuntimeError("Expected FP32 device readouts without a fallback")
    finally:
        env.close()
        if rec.video is not None:
            rec.close()
        if backend is not None:
            backend.close()
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("replay", "policy"))
    p.add_argument("--arm", choices=("cpu", "port"), default="cpu")
    p.add_argument(
        "--out",
        type=Path,
        help="A new output directory; by default create a directory in the current working directory.",
    )
    p.add_argument(
        "--selector", type=int, help="TT runtime selector for the port policy"
    )
    p.add_argument(
        "--node",
        type=int,
        help="Expected Linux /dev/tenstorrent minor for the port policy",
    )
    p.add_argument(
        "--strict",
        action="store_true",
        help="Also require byte-identical initial observation, trained head and actions.",
    )
    args = p.parse_args()
    if (
        args.mode == "policy"
        and args.arm == "port"
        and (
            args.node is None
            or args.selector is None
            or not os.environ.get("TT_WORKER_PYTHON")
        )
    ):
        p.error(
            "Set TT_WORKER_PYTHON to your TT-XLA interpreter and provide --selector and --node."
        )
    if args.mode == "policy" and args.arm == "port":
        worker = Path(os.environ["TT_WORKER_PYTHON"]).expanduser()
        if (
            not os.access(worker, os.X_OK)
            or not Path(f"/dev/tenstorrent/{args.node}").is_char_device()
        ):
            p.error(
                "Check TT_WORKER_PYTHON and the minor number from /dev/tenstorrent."
            )
        os.environ["TT_WORKER_PYTHON"] = str(worker.absolute())
    if not shutil.which("ffmpeg"):
        p.error("Install ffmpeg to encode the rollout video.")
    if args.out:
        out = args.out
        out.mkdir(parents=True, exist_ok=False)
    else:
        out = Path(
            tempfile.mkdtemp(prefix=f"pusht-{args.mode}-{args.arm}-", dir=Path.cwd())
        )
    reference = json.loads((ROOT / "reports/pusht-seed42.json").read_text())[args.arm]
    report = run(args, out, reference)
    (out / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), f"\nOutputs: {out}", flush=True)
    if not report["same_outcome"] or (
        args.strict
        and not all(
            report.get(k, True)
            for k in ("same_actions", "same_initial_observation", "same_head")
        )
    ):
        raise SystemExit(
            "Results differ from the recorded experiment; see result.json."
        )


if __name__ == "__main__":
    main()
