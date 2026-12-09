"""Replay an archived pi0 or Octo action trace in a fresh LIBERO Object simulator."""

import argparse
import gzip
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/fp32-nov29/tasks"))
from capture_video import Recorder


def main():
    with gzip.open(ROOT / "reports/libero-actions.json.gz", "rt") as stream:
        cases = json.load(stream)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=cases)
    parser.add_argument(
        "--out", type=Path, help="New directory for the video and JSON report"
    )
    args = parser.parse_args()
    source = Path(
        os.environ.get("LIBERO_SOURCE", Path(sys.prefix) / "src/LIBERO")
    ).resolve()
    assets = source / "libero/libero"
    if not (assets / "assets").is_dir() or not shutil.which("ffmpeg"):
        parser.error("Run scripts/setup-libero.sh and install ffmpeg first.")
    if args.out:
        out = args.out.resolve()
        out.mkdir(parents=True, exist_ok=False)
    else:
        out = Path(tempfile.mkdtemp(prefix=args.case + "-", dir=Path.cwd()))
    sys.path.insert(0, str(source))
    os.environ.update(LIBERO_CONFIG_PATH=str(out))
    for key, value in {
        "MUJOCO_GL": "egl",
        "PYOPENGL_PLATFORM": "egl",
        "EGL_PLATFORM": "surfaceless",
        "LIBGL_ALWAYS_SOFTWARE": "1",
    }.items():
        os.environ.setdefault(key, value)
    config = {
        k: str(assets / v)
        for k, v in {
            "benchmark_root": ".",
            "bddl_files": "bddl_files",
            "init_states": "init_files",
            "assets": "assets",
        }.items()
    }
    config["datasets"] = str(out)
    (out / "config.yaml").write_text(yaml.safe_dump(config))
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    saved = cases[args.case]
    actions = np.asarray(saved["actions"], dtype="<f4")
    if hashlib.sha256(actions.tobytes()).hexdigest() != saved["sha256"]:
        raise ValueError("Archived action checksum mismatch")
    suite = benchmark.get_benchmark_dict()["libero_object"]()
    task = suite.get_task(0)
    env = OffScreenRenderEnv(
        bddl_file_name=str(
            assets / "bddl_files" / task.problem_folder / task.bddl_file
        ),
        camera_heights=256,
        camera_widths=256,
    )
    rec = Recorder(out / "rollout.mp4", 10)
    try:
        np.random.seed(7)
        env.seed(7)
        env.reset()
        env.set_init_state(suite.get_task_init_states(0)[0])
        for _ in range(10):
            env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])

        def frame():
            rec.write(
                env.sim.render(camera_name="agentview", width=256, height=256)[::-1]
            )

        frame()
        for steps, action in enumerate(actions, 1):
            _, _, done, _ = env.step(action.tolist())
            if steps % 2 == 0 or done:
                frame()
            if done:
                break
    finally:
        if rec.video is not None:
            rec.close()
        env.close()
    result = {
        "case": args.case,
        "mode": "saved action replay",
        "task": task.language,
        "task_id": 0,
        "initial_state": 0,
        "seed": 7,
        "steps": steps,
        "success": bool(done),
        "action_sha256": saved["sha256"],
    }
    result["same_outcome"] = (steps, bool(done)) == (saved["steps"], saved["success"])
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), f"\nOutputs: {out}")
    if not result["same_outcome"]:
        raise SystemExit("Simulator outcome differs from the archived run")


if __name__ == "__main__":
    main()
