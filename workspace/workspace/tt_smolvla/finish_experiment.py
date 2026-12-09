"""학습 종료와 최종 체크포인트를 확인한 뒤, 전체 LIBERO 평가를 실행한다.

한 실험에 감시 프로세스 하나만 접근하도록 잠금을 유지한다.
학습이 종료돼도 목표 step·VLM 동결·작업 범위가 맞아야 평가로 넘어간다.
"""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .isolate_training import process_identity
from .runtime import ROOT


def main():
    """학습 종료를 기다리고 최종 저장 세트를 검증한 후 평가를 실행한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-pid", type=int, required=True)
    parser.add_argument("--target-step", type=int, default=1000)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes-per-task", type=int, default=10)
    parser.add_argument("--evaluation-batch-size", type=int, default=20)
    args = parser.parse_args()
    args.checkpoint = args.checkpoint.resolve()
    args.output = args.output.resolve()
    # 학습을 기다리는 동안부터 평가가 끝날 때까지 독점 잠금을 유지한다.
    # 두 감시 프로세스가 같은 NPU 묶음에 평가를 중복 실행하지 않도록 한다.
    monitor_lock = (args.checkpoint / "evaluation_monitor.lock").open("a+")
    try:
        fcntl.flock(monitor_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        monitor_lock.close()
        raise RuntimeError("An evaluation monitor already owns this experiment") from error
    status_file = args.checkpoint / "experiment_status.json"

    def status(phase, **details):
        """단계와 진행 정보를 임시 파일에 쓴 뒤 상태 파일을 한 번에 교체한다."""
        record = {"phase": phase, "target_step": args.target_step,
                  "training_pid": args.training_pid, "monitor_pid": os.getpid(),
                  "updated_unix": time.time(), **details}
        temporary = status_file.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2))
        temporary.replace(status_file)
        print(json.dumps(record), flush=True)

    training_identity = process_identity(args.training_pid)
    next_heartbeat = 0
    # PID뿐 아니라 시작 시각도 비교해 같은 번호로 생긴 다른 프로세스를 기다리지 않는다.
    while training_identity is not None and process_identity(args.training_pid) == training_identity:
        if time.monotonic() >= next_heartbeat:
            progress = {}
            log = args.checkpoint / "train.jsonl"
            if log.is_file():
                lines = log.read_text().splitlines()
                if lines:
                    try:
                        progress["last_completed_step"] = json.loads(lines[-1])["step"]
                    except json.JSONDecodeError:
                        pass  # 학습 프로세스가 마지막 로그 줄을 쓰는 중이면 다음 확인 때 다시 읽는다.
            status("waiting_for_training", training_process_identity=training_identity, **progress)
            next_heartbeat = time.monotonic() + 60
        time.sleep(10)
    # 이후 latest 링크가 바뀌어도 같은 가중치를 평가하도록 완성된 저장 폴더를 고정한다.
    generation = (args.checkpoint / "latest").resolve()
    manifest = json.loads((generation / "manifest.json").read_text())
    # 프로세스 종료만으로 학습 완료를 판단하지 않고 저장된 목표 step과 동결 여부를 확인한다.
    if manifest.get("step") != args.target_step or not manifest.get("vlm_unchanged"):
        status("training_failed", last_saved_step=manifest.get("step"))
        raise RuntimeError("Training exited without the requested, freeze-verified checkpoint")
    if manifest["action_sha256_before"] == manifest["action_sha256_after"]:
        status("training_failed", reason="Action expert weights did not change")
        raise RuntimeError("Action post-training did not update the action expert")
    if manifest["vlm_sha256_before"] != manifest["vlm_sha256_after"]:
        status("training_failed", reason="Frozen VLM hashes disagree")
        raise RuntimeError("The final checkpoint changed the frozen VLM")
    suites = manifest["data"]["suites"]
    if set(suites) != {"libero_spatial", "libero_object", "libero_goal", "libero_10"}:
        raise RuntimeError("The final experiment requires post-training on all four standard suites")
    if len(manifest["data"]["tasks"]) != 40 or manifest["args"]["constraint_horizon"] < 10:
        raise RuntimeError("Incomplete training task coverage or execution-horizon constraints")
    if min(manifest["args"]["joint_weight"], manifest["args"]["eef_weight"]) <= 0:
        raise RuntimeError("Both requested physical constraints must be enabled")
    planned = 40 * args.episodes_per_task
    status("evaluation_running", training_step=manifest["step"], planned_episodes=planned)
    command = [sys.executable, "-m", "tt_smolvla.batched_evaluate", "--checkpoint", str(generation),
               "--stats", str(args.checkpoint / "stats.json"),
               "--suites", *suites, "--episodes-per-task", str(args.episodes_per_task),
               "--batch-size", str(args.evaluation_batch_size), "--device-ids", *map(str, manifest["args"]["device_ids"]),
               "--action-horizon", "10", "--output", str(args.output.resolve()), "--video"]
    if manifest["args"].get("native_vision"):
        command.append("--native-vision")
    with (args.checkpoint / "evaluation.log").open("w") as stream:
        result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        status("evaluation_failed", returncode=result.returncode)
        raise RuntimeError("LIBERO evaluation failed; inspect evaluation.log")
    summary = json.loads((args.output / "summary.json").read_text())
    if not summary["completed"] or summary["episodes"] != planned:
        status("evaluation_failed", reason="Incomplete rollout count")
        raise RuntimeError("LIBERO evaluation did not produce all requested rollouts")
    status("completed", episodes=summary["episodes"], successes=summary["successes"],
           success_rate=summary["success_rate"], success_rate_ci95_wilson=summary["success_rate_ci95_wilson"])


if __name__ == "__main__":
    main()
