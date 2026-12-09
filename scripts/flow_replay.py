"""Apply the captured control at every physical step of the original Adroit Hammer environment."""

import argparse
import gzip
import json
import sys
import tempfile
from pathlib import Path

import mj_envs  # noqa: F401 - registers hammer-v0
import numpy as np
from mjrl.utils.gym_env import GymEnv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/fp32-nov29/tasks"))
from capture_video import Recorder


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=(42, 43), default=42)
    p.add_argument("--arm", choices=("cpu", "port"), default="port")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.out:
        out = args.out
        out.mkdir(parents=True, exist_ok=False)
    else:
        out = Path(
            tempfile.mkdtemp(prefix=f"flow-{args.seed}-{args.arm}-", dir=Path.cwd())
        )
    with gzip.open(ROOT / "reports/flow-hammer.json.gz", "rt") as f:
        ref = json.load(f)[f"{args.seed}-{args.arm}"]
    actions = np.asarray(ref["actions"], dtype=np.float32)
    env = GymEnv("hammer-v0")
    np.random.seed(args.seed)
    env.reset(seed=args.seed)
    sim = env.env.unwrapped.sim
    rec = Recorder(out / "rollout.mp4", 20)
    states = []
    rewards = []
    ever = False
    try:
        for i, action in enumerate(actions):
            if i % 6 == 0:
                rec.write(sim.render(256, 256, camera_name="top", device_id=0)[::-1])
                states.append(sim.data.qpos.copy())
            _, reward, done, info = env.step(action)
            rewards.append(float(reward))
            ever |= bool(info["goal_achieved"])
            if done:
                break
    finally:
        if rec.video is not None:
            rec.close()
        env.env.close()
    state_error = None
    if len(states) == len(ref["qpos"]):
        state_error = float(np.max(np.abs(np.asarray(states) - ref["qpos"])))
    reward_match = np.array_equal(rewards, ref["rewards"])
    result = dict(
        seed=args.seed,
        arm=args.arm,
        mode="saved action replay",
        steps=len(rewards),
        success=bool(info["goal_achieved"]),
        ever_achieved=ever,
        same_rewards=bool(reward_match),
        max_abs_qpos=state_error,
    )
    result["same_outcome"] = bool(
        done and len(rewards) == len(actions) and not result["success"] and not ever
    )
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), "\nOutputs:", out)
    if (
        not result["same_outcome"]
        or not reward_match
        or state_error is None
        or state_error > 1e-7
    ):
        raise SystemExit(
            "FlowPolicy replay differs from the archived physical state or outcome."
        )


if __name__ == "__main__":
    main()
