"""LIBERO 환경을 하나씩 실행하며 실제 작업 성공률을 측정한다.

현재 영상·로봇 상태로 행동 묶음을 예측하고, 앞부분을 실행한 뒤 다시 관측한다.
이처럼 실행 결과를 다음 예측에 반영하는 방식을 폐루프 제어라고 한다.
여러 환경을 동시에 평가하는 경로는 batched_evaluate.py에 있다.
"""
import argparse
import json
import math
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from .data import BatchProcessor
from .model import load_policy
from .tt_backend import TTBackend, install_ttnn


def wilson(successes, trials):
    """성공 횟수와 시도 횟수로 Wilson 방식의 성공률 95% 신뢰 구간을 계산한다."""
    z = 1.959963984540054
    p = successes / trials
    center = (p + z*z/(2*trials)) / (1 + z*z/trials)
    radius = z * math.sqrt(p*(1-p)/trials + z*z/(4*trials*trials)) / (1 + z*z/trials)
    return [center - radius, center + radius]


def main():
    """단일 환경에서 관측·행동 예측·실행을 반복하고 성공률과 영상을 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Training output directory containing pretrained_model and stats.json")
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--episodes-per-task", type=int, default=10)
    parser.add_argument("--task-ids", type=int, nargs="+")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--action-horizon", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=["ttnn", "cpu"], default="ttnn")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    if args.episodes_per_task < 1 or not 1 <= args.action_horizon <= 50:
        raise ValueError("Invalid episode count or action horizon")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "rollouts.jsonl").exists():
        raise FileExistsError("Use a fresh evaluation output directory to avoid mixing runs")
    policy = load_policy(args.checkpoint / "pretrained_model")
    policy.eval()
    processor = BatchProcessor(policy, json.loads((args.checkpoint / "stats.json").read_text()))
    backend = TTBackend(args.device_id, args.precision) if args.backend == "ttnn" else None
    if backend is not None:
        install_ttnn(policy, backend)
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.transform_utils import quat2axisangle

    suite = benchmark.get_benchmark_dict()[args.suite](task_order_index=0)
    ids = list(range(suite.n_tasks)) if args.task_ids is None else args.task_ids
    limits = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
    horizon = limits[args.suite]
    results, inference_seconds = [], []
    start = time.perf_counter()
    try:
        for task_id in ids:
            task = suite.get_task(task_id)
            bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
            initial = torch.load(Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file,
                                 weights_only=False)
            env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=128, camera_widths=128,
                                     control_freq=20, horizon=horizon + 10)
            try:
                env.seed(args.seed)
                for episode in range(args.episodes_per_task):
                    noise_generator = torch.Generator().manual_seed(args.seed + task_id * 1009 + episode * 100003)
                    env.reset()
                    # 공식 초기 상태를 사용해 평가마다 로봇·물체의 출발 조건을 맞춘다.
                    initial_index = episode % len(initial)
                    obs = env.set_init_state(initial[initial_index])
                    for _ in range(10):
                        obs, _, _, _ = env.step(np.zeros(7))
                    queue, frames = deque(), []
                    success = False
                    episode_start = time.perf_counter()
                    for step in range(horizon):
                        if not queue:
                            # 앞서 예측한 행동을 다 썼으면 최신 관측으로 다음 행동 묶음을 만든다.
                            state = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                                                    obs["robot0_gripper_qpos"]]).astype(np.float32)
                            raw = {"state": torch.from_numpy(state[None]), "task": [task.language],
                                   "image": torch.from_numpy(obs["agentview_image"][::-1].copy()[None]),
                                   "image2": torch.from_numpy(obs["robot0_eye_in_hand_image"][::-1].copy()[None])}
                            batch = processor(raw)
                            tick = time.perf_counter()
                            with torch.inference_mode():
                                noise = torch.randn(1, policy.config.chunk_size, policy.config.max_action_dim,
                                                    generator=noise_generator)
                                chunk = processor.unnormalize(policy.predict_action_chunk(batch, noise=noise))[0].clamp(-1, 1).numpy()
                            inference_seconds.append(time.perf_counter() - tick)
                            # 긴 예측 묶음의 앞부분만 사용하여 다음 관측을 자주 반영한다.
                            queue.extend(chunk[:args.action_horizon])
                        obs, _, _, _ = env.step(queue.popleft())
                        if args.video:
                            frames.append(obs["agentview_image"][::-1].copy())
                        # 성공 여부는 손실이나 눈대중이 아니라 LIBERO의 작업 성공 조건으로만 판정한다.
                        success = bool(env.check_success())
                        if success:
                            break
                    row = {"task_id": task_id, "task": task.language, "episode": episode,
                           "initial_state_index": initial_index, "success": success,
                           "steps": step + 1, "wall_seconds": time.perf_counter() - episode_start}
                    results.append(row)
                    with (args.output / "rollouts.jsonl").open("a") as stream:
                        stream.write(json.dumps(row) + "\n")
                    print(json.dumps(row), flush=True)
                    if args.video:
                        import imageio.v2 as imageio

                        imageio.mimsave(args.output / f"task_{task_id}_episode_{episode}.mp4", frames, fps=20)
                    successes = sum(int(r["success"]) for r in results)
                    summary = {"suite": args.suite, "task_ids": ids, "episodes": len(results),
                               "successes": successes, "success_rate": successes / len(results),
                               "success_rate_ci95_wilson": wilson(successes, len(results)),
                               "completed": len(results) == len(ids)*args.episodes_per_task,
                               "checkpoint": str(args.checkpoint.resolve()), "seed": args.seed,
                               "action_horizon": args.action_horizon, "max_steps": horizon,
                               "denoising_steps": policy.config.num_steps,
                               "chunk_latency_mean_seconds": float(np.mean(inference_seconds)),
                               "chunk_latency_p95_seconds": float(np.percentile(inference_seconds, 95)),
                               "wall_seconds": time.perf_counter() - start,
                               "backend": backend.statistics() if backend is not None else {"execution": "cpu"},
                               "per_task": {str(i): {"successes": sum(int(r["success"]) for r in results if r["task_id"] == i),
                                                    "episodes": sum(r["task_id"] == i for r in results)} for i in ids}}
                    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
            finally:
                env.close()
    finally:
        if backend is not None:
            backend.close()


if __name__ == "__main__":
    main()
