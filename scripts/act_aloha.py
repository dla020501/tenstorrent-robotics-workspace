"""Run the original ACT CPU policy in the ALOHA Transfer Cube simulator, seed 42."""

import argparse
import gzip
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from multiprocessing.connection import Connection
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("EGL_PLATFORM", "surfaceless")
os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
import numpy as np
import torch
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from policy_assets import load_policy

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "experiments/fp32-nov29/tasks/act_full_env.py"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("policy", "replay"))
    p.add_argument(
        "--arm",
        choices=("release", "cpu", "tt"),
        default="release",
        help="Weights used by the archived CPU policy",
    )
    p.add_argument(
        "--checkpoint",
        type=Path,
        help="Exact saved post-training checkpoint for cpu/tt policy mode",
    )
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--strict",
        action="store_true",
        help="Also require identical observation and action hashes.",
    )
    args = p.parse_args()
    if args.mode == "policy" and args.arm != "release" and not args.checkpoint:
        p.error(
            "For a trained policy provide its matching --checkpoint, or use replay."
        )
    if args.checkpoint and (args.mode != "policy" or args.arm == "release"):
        p.error("--checkpoint is only for a trained cpu/tt policy.")
    if args.out:
        out = args.out
        out.mkdir(exist_ok=False, parents=True)
    else:
        out = Path(
            tempfile.mkdtemp(prefix=f"act-{args.mode}-{args.arm}-", dir=Path.cwd())
        )
    ref = json.loads((ROOT / "reports/act-aloha-seed42.json").read_text())[args.arm]
    if args.mode == "policy":
        torch.set_num_threads(4)
        policy = load_policy(
            "lerobot/act_aloha_sim_transfer_cube_human",
            "ba73b2766f1371cdc133ca4efb97eb090d744625",
            "f8bc4fa4ba67255cf7edfef9a20bc5374a53d6abeaad4cbe6201cf3b4889a9aa",
            "42772891cb6eba1e7bc36ad8e12c0fa0723c61f036fa235c725ce6026e6e81df",
            ACTConfig,
            ACTPolicy,
        )
        if args.checkpoint:
            with args.checkpoint.open("rb") as f:
                if (
                    hashlib.file_digest(f, "sha256").hexdigest()
                    != ref["checkpoint_sha256"]
                ):
                    raise ValueError("Checkpoint digest differs from the archived arm.")
            policy.load_state_dict(
                torch.load(args.checkpoint, weights_only=True, map_location="cpu")
            )
        policy.eval()
    else:
        with gzip.open(ROOT / "reports/act-actions.json.gz", "rt") as f:
            saved = np.asarray(json.load(f)[args.arm], dtype="<f4")
        if hashlib.sha256(saved.tobytes()).hexdigest() != ref["applied_actions_sha256"]:
            raise ValueError("Archived ACT action checksum mismatch")
    actions = []
    calls = 0
    # Keep physics and rendering in their own interpreter, as in the original experiment.
    with (
        tempfile.TemporaryDirectory() as work,
        socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server,
    ):
        address = str(Path(work) / "sim.sock")
        server.bind(address)
        server.listen(1)
        server.settimeout(1)
        proc = subprocess.Popen(
            [sys.executable, str(SIM), address, str((out / "rollout.mp4").resolve())]
        )
        try:
            deadline = time.monotonic() + 120
            while True:
                try:
                    sock, _ = server.accept()
                    break
                except socket.timeout:
                    if proc.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError(
                            "ALOHA simulator did not connect; check its startup output."
                        )
            with Connection(sock.detach()) as conn:
                while True:
                    msg = conn.recv()
                    if msg[0] == "done":
                        sim = msg[1]
                        break
                    _, image, state = msg
                    if args.mode == "policy":
                        img = (
                            torch.from_numpy(image.copy())
                            .permute(2, 0, 1)[None]
                            .float()
                            / 255
                        )
                        state = torch.from_numpy(state.copy()).float()[None]
                        with torch.no_grad():
                            chunk = policy.predict_action_chunk(
                                {
                                    "observation.images.top": img,
                                    "observation.state": state,
                                }
                            )[0].numpy()
                        calls += 1
                    else:
                        chunk = saved[len(actions) : len(actions) + 100]
                    if chunk.shape != (100, 14) or not np.isfinite(chunk).all():
                        raise ValueError("Invalid ACT action chunk")
                    actions.extend(chunk)
                    conn.send(chunk)
            if proc.wait(timeout=45):
                raise RuntimeError("ALOHA simulator exited unsuccessfully")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    arr = np.asarray(actions[: sim["steps"]], dtype="<f4")
    act_sha = hashlib.sha256(arr.tobytes()).hexdigest()
    if act_sha != sim["applied_actions_sha256"]:
        raise ValueError("Simulated actions differ from the actions sent by the parent")
    result = dict(
        mode=args.mode,
        weights=args.arm,
        inference_device="cpu" if args.mode == "policy" else None,
        seed=42,
        success=sim["success"],
        steps=sim["steps"],
        max_reward=sim["max_reward"],
        policy_calls=calls,
        action_sha256=act_sha,
        same_actions=act_sha == ref["applied_actions_sha256"],
        initial_observation_sha256=sim["initial_observation_sha256"],
        same_initial_observation=sim["initial_observation_sha256"]
        == ref["initial_observation_sha256"],
    )
    result["same_outcome"] = all(
        result[k] == ref[k] for k in ("success", "steps", "max_reward")
    )
    np.save(out / "actions.npy", arr)
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), "\nOutputs:", out)
    if not result["same_outcome"] or (
        args.strict
        and not (result["same_actions"] and result["same_initial_observation"])
    ):
        raise SystemExit("ACT run differs from reference")


if __name__ == "__main__":
    main()
