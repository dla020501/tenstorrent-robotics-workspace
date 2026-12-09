"""여러 LIBERO 환경의 관측을 모아 하나의 NPU mesh에서 행동을 함께 예측한다.

각 CPU 작업 프로세스는 자기 MuJoCo 환경과 카메라 렌더링을 담당한다.
부모 프로세스는 관측 수집 → 배치 추론 → 행동 전달 → 성공 여부 기록을 반복한다.
mesh는 여러 NPU를 묶어 같은 모델을 실행하는 장치 묶음이다.
GUI 창 없이 OffScreenRenderEnv로 실행하지만, 모델에 넣을 카메라 영상은 생성한다.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from .data import BatchProcessor
from .evaluate import wilson
from .model import load_policy, parameter_digest
from .tt_backend import TTBackend, install_ttnn

# 각 suite에서 한 에피소드에 허용하는 정책 행동 수이며, 초기 안정화 10 step은 별도이다.
LIMITS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}


def observation(raw):
    """시뮬레이터 관측에서 8차원 로봇 상태와 위아래를 보정한 두 카메라 영상을 꺼낸다."""
    from robosuite.utils.transform_utils import quat2axisangle

    return {"state": np.concatenate([raw["robot0_eef_pos"], quat2axisangle(raw["robot0_eef_quat"]),
                                     raw["robot0_gripper_qpos"]]).astype(np.float32),
            "image": raw["agentview_image"][::-1].copy(),
            "image2": raw["robot0_eye_in_hand_image"][::-1].copy()}


def environment_worker(connection, output, video):
    """부모의 start·step·close 명령을 받아 CPU 환경을 실행하고 결과를 돌려준다."""
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    env = None
    env_key = None
    try:
        while True:
            command, payload = connection.recv()
            if command == "close":
                break
            if command == "start":
                # 새 에피소드의 작업·초기 상태·난수 시드를 부모에게 전달받는다.
                suite_name, task_id, episode, seed = payload
                suite = benchmark.get_benchmark_dict()[suite_name](task_order_index=0)
                task = suite.get_task(task_id)
                np.random.seed(seed)
                if env_key != (suite_name, task_id):
                    if env is not None:
                        env.close()
                    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
                    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=128, camera_widths=128,
                                             control_freq=20, horizon=LIMITS[suite_name] + 10)
                    env_key = (suite_name, task_id)
                env.seed(seed)
                env.reset()
                states = torch.load(Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file,
                                    weights_only=False)
                initial_index = episode % len(states)
                raw = env.set_init_state(states[initial_index])
                # 공식 초기 상태를 적용한 뒤 10 step 동안 영점 명령으로 안정화한다.
                for _ in range(10):
                    raw, _, _, _ = env.step(np.zeros(7))
                steps = 0
                frames = []
                started = time.perf_counter()
                connection.send({"obs": observation(raw), "task": task.language, "initial_state_index": initial_index})
            elif command == "step":
                success = False
                # 부모가 예측한 앞쪽 행동들을 순서대로 실행하고, 성공하면 즉시 멈춘다.
                for action in payload:
                    raw, _, _, _ = env.step(action)
                    steps += 1
                    if video:
                        frames.append(raw["agentview_image"][::-1].copy())
                    success = bool(env.check_success())
                    if success or steps >= LIMITS[suite_name]:
                        break
                finished = success or steps >= LIMITS[suite_name]
                if finished and video:
                    import imageio.v2 as imageio

                    imageio.mimsave(Path(output) / f"{suite_name}_task_{task_id}_episode_{episode}.mp4", frames, fps=20)
                connection.send({"obs": observation(raw), "finished": finished, "success": success,
                                 "steps": steps, "wall_seconds": time.perf_counter() - started})
            else:
                raise ValueError(f"Unknown environment command {command}")
    except EOFError:
        pass
    except Exception:  # noqa: BLE001 - 작업 프로세스의 예외를 부모에게 보내 부모에서 다시 발생시킨다.
        try:
            connection.send({"error": traceback.format_exc()})
        except (BrokenPipeError, EOFError):
            pass
    finally:
        if env is not None:
            env.close()
        connection.close()


def receive(connection, process):
    """응답을 기다리며 작업 프로세스 종료나 전달된 예외를 부모의 오류로 처리한다."""
    while not connection.poll(1):
        if not process.is_alive():
            raise RuntimeError(f"Environment process {process.pid} exited with {process.exitcode}")
    result = connection.recv()
    if "error" in result:
        raise RuntimeError(result["error"])
    return result


def summarize(records, expected, args, latencies, backend, started):
    """개별 기록으로 전체·suite·작업별 성공률을 집계하고 누락된 평가가 없는지 판단한다."""
    successes = sum(int(row["success"]) for row in records)
    per_suite = {}
    for suite in args.suites:
        selected = [row for row in records if row["suite"] == suite]
        wins = sum(int(row["success"]) for row in selected)
        per_suite[suite] = {"episodes": len(selected), "successes": wins,
                            "success_rate": wins/len(selected) if selected else None,
                            "success_rate_ci95_wilson": wilson(wins, len(selected)) if selected else None,
                            "per_task": {str(task): {"episodes": sum(r["task_id"] == task for r in selected),
                                                     "successes": sum(int(r["success"]) for r in selected if r["task_id"] == task)}
                                         for task in args.task_ids}}
    observed = {(row["suite"], row["task_id"], row["episode"]) for row in records}
    # 개수뿐 아니라 suite·작업·에피소드 식별자 전체가 맞아야 완료로 표시한다.
    return {"completed": observed == expected and len(records) == len(expected), "episodes": len(records),
            "expected_episodes": len(expected), "successes": successes,
            "success_rate": successes/len(records) if records else None,
            "success_rate_ci95_wilson": wilson(successes, len(records)) if records else None,
            "per_suite": per_suite, "base_seed": args.seed, "action_horizon": args.action_horizon,
            "max_steps": {suite: LIMITS[suite] for suite in args.suites}, "denoising_steps": args.denoising_steps,
            "batch_size": args.batch_size, "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_identity": args.checkpoint_identity,
            "normalization_sha256": args.normalization_sha256,
            "settling_steps": 10, "settling_action": [0.0] * 7,
            "batch_chunk_latency_mean_seconds": float(np.mean(latencies)) if latencies else None,
            "batch_chunk_latency_p95_seconds": float(np.percentile(latencies, 95)) if latencies else None,
            "wall_seconds": time.perf_counter() - started, "backend": backend.statistics()}


def main():
    """체크포인트를 확인하고 CPU 환경들과 NPU 배치 추론을 연결해 평가한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--stats", type=Path, help="Normalization statistics when selecting an immutable checkpoint generation")
    parser.add_argument("--suites", nargs="+", default=list(LIMITS), choices=list(LIMITS))
    parser.add_argument("--task-ids", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--episodes-per-task", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--device-ids", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--action-horizon", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--native-vision", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.batch_size % len(args.device_ids):
        raise ValueError("Evaluation batch size must divide across the mesh")
    if not 1 <= args.action_horizon <= 50 or args.episodes_per_task < 1:
        raise ValueError("Invalid action horizon or episode count")
    if len(set(args.suites)) != len(args.suites) or len(set(args.task_ids)) != len(args.task_ids):
        raise ValueError("Duplicate suites or task IDs are not allowed")
    if (args.output / "rollouts.jsonl").exists():
        raise FileExistsError("Use a fresh evaluation output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    policy = load_policy(args.checkpoint / "pretrained_model")
    # 평가할 가중치가 학습 종료 시 저장한 값과 정확히 같은지 확인한다.
    args.checkpoint_identity = {
        "policy_sha256": parameter_digest(policy),
        "vlm_sha256": parameter_digest(policy.model.vlm_with_expert.vlm),
        "action_expert_sha256": parameter_digest(policy.model.vlm_with_expert.lm_expert),
    }
    manifest_path = args.checkpoint / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        for saved, actual in [("vlm_sha256_after", "vlm_sha256"),
                              ("action_sha256_after", "action_expert_sha256")]:
            if manifest.get(saved) != args.checkpoint_identity[actual]:
                raise RuntimeError(f"Evaluation weights disagree with checkpoint manifest: {saved}")
        if (manifest.get("policy_sha256_after") is not None
                and manifest["policy_sha256_after"] != args.checkpoint_identity["policy_sha256"]):
            raise RuntimeError("Evaluation weights disagree with the complete policy checkpoint")
        args.checkpoint_identity["training_step"] = manifest["step"]
    args.denoising_steps = policy.config.num_steps
    policy.eval()
    stats_bytes = (args.stats or args.checkpoint / "stats.json").read_bytes()
    # 정규화 통계도 모델 동작의 일부이므로 해시를 함께 기록한다.
    args.normalization_sha256 = hashlib.sha256(stats_bytes).hexdigest()
    processor = BatchProcessor(policy, json.loads(stats_bytes))
    backend = TTBackend(device_ids=args.device_ids)
    install_ttnn(policy, backend)
    if args.native_vision:
        from .native_vision import install_native_vision

        install_native_vision(policy, backend)
    cases = [(suite, task, episode) for suite in args.suites for task in args.task_ids
             for episode in range(args.episodes_per_task)]
    expected = set(cases)
    # NPU를 관리하는 부모와 독립적인 파이썬 프로세스로 각 CPU 환경을 시작한다.
    context = mp.get_context("spawn")
    workers = []
    records, latencies = [], []
    started = time.perf_counter()
    try:
        for _ in range(min(args.batch_size, len(cases))):
            parent, child = context.Pipe()
            process = context.Process(target=environment_worker, args=(child, str(args.output.resolve()), args.video))
            process.start()
            child.close()
            workers.append((parent, process))
        for offset in range(0, len(cases), args.batch_size):
            selected = cases[offset:offset + args.batch_size]
            infos, generators = [], []
            for (connection, _), (suite, task, episode) in zip(workers, selected):
                # 각 에피소드의 환경과 행동 생성 잡음이 재현되도록 고유 시드를 계산한다.
                seed = args.seed + args.suites.index(suite)*1_000_003 + task*1009 + episode*100_003
                connection.send(("start", (suite, task, episode, seed)))
                generators.append(torch.Generator().manual_seed(seed))
            for connection, process in workers[:len(selected)]:
                infos.append(receive(connection, process))
            active = [True] * len(selected)
            while any(active):
                # 마지막 묶음이 배치 크기보다 작으면 마지막 관측을 복사해 크기를 맞춘다.
                # 이미 끝난 슬롯과 채움용 슬롯은 환경을 실행하거나 평가 횟수에 포함하지 않는다.
                padded = infos + [infos[-1]] * (args.batch_size - len(infos))
                raw = {key: torch.from_numpy(np.stack([info["obs"][key] for info in padded]))
                       for key in ["state", "image", "image2"]}
                raw["task"] = [info["task"] for info in padded]
                noise_rows = [torch.randn(policy.config.chunk_size, policy.config.max_action_dim, generator=generator)
                              for generator in generators]
                noise_rows += [noise_rows[-1]] * (args.batch_size - len(noise_rows))
                tick = time.perf_counter()
                # 여러 환경의 관측을 한 배치로 모아 NPU에서 행동 묶음을 예측한다.
                with torch.inference_mode():
                    actions = processor.unnormalize(policy.predict_action_chunk(processor(raw), noise=torch.stack(noise_rows))).clamp(-1, 1).numpy()
                latencies.append(time.perf_counter() - tick)
                for slot, (connection, _) in enumerate(workers[:len(selected)]):
                    if active[slot]:
                        # 전체 예측 중 앞 action_horizon개만 실행한 뒤 새 관측으로 다시 예측한다.
                        connection.send(("step", actions[slot, :args.action_horizon]))
                for slot, (connection, process) in enumerate(workers[:len(selected)]):
                    if not active[slot]:
                        continue
                    response = receive(connection, process)
                    infos[slot]["obs"] = response["obs"]
                    if response["finished"]:
                        active[slot] = False
                        suite, task, episode = selected[slot]
                        row = {"suite": suite, "task_id": task, "task": infos[slot]["task"], "episode": episode,
                               "initial_state_index": infos[slot]["initial_state_index"], "success": response["success"],
                               "steps": response["steps"], "wall_seconds": response["wall_seconds"],
                               "env_and_noise_seed": args.seed + args.suites.index(suite)*1_000_003 + task*1009 + episode*100_003}
                        records.append(row)
                        with (args.output / "rollouts.jsonl").open("a") as stream:
                            stream.write(json.dumps(row) + "\n")
                        print(json.dumps(row), flush=True)
                        summary = summarize(records, expected, args, latencies, backend, started)
                        # 에피소드가 끝날 때마다 요약을 교체해 진행 중 결과도 읽을 수 있게 한다.
                        temporary = args.output / "summary.pending"
                        temporary.write_text(json.dumps(summary, indent=2))
                        temporary.replace(args.output / "summary.json")
    finally:
        # 정상 종료를 먼저 요청하고, 응답하지 않는 작업만 시간 제한 후 종료한다.
        for connection, process in workers:
            if process.is_alive():
                try:
                    connection.send(("close", None))
                except (BrokenPipeError, EOFError):
                    pass
            process.join(timeout=10)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
            connection.close()
        backend.close()


if __name__ == "__main__":
    main()
