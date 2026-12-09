"""체크포인트를 확보한 뒤 NPU 접근 범위를 4개 장치로 제한하여 학습을 재개한다.

기존 학습과 평가 감시 프로세스를 종료하고 장치 점유·수치 검증 후 다시 실행한다.
PID가 재사용되어 다른 프로세스를 잘못 종료하지 않도록 시작 시각도 확인한다.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from .runtime import ROOT


def process_identity(pid):
    """살아 있는 프로세스의 시작 시각을 반환하고, 없거나 좀비 상태이면 None을 반환한다."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return None
    # /proc/stat의 시작 시각은 PID가 재사용되면 달라진다. Z는 종료 후 정리 대기인 좀비 상태다.
    return None if fields[0] == "Z" else fields[19]


def stop_owned(pid, identity, sig):
    """시작 시각까지 일치하는 프로세스에만 종료 신호를 보내고 종료를 기다린다."""
    current = process_identity(pid)
    if current is None:
        return
    if current != identity:
        raise RuntimeError(f"PID {pid} now belongs to another process")
    os.kill(pid, sig)
    deadline = time.monotonic() + 180
    while process_identity(pid) == identity:
        if time.monotonic() >= deadline:
            raise TimeoutError(f"PID {pid} has not exited cleanly")
        time.sleep(1)


def main():
    """완전한 체크포인트 확인 → 기존 작업 종료 → 장치 검증 → 학습·평가 감시 재개를 수행한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-pid", type=int, required=True)
    parser.add_argument("--monitor-pid", type=int, required=True)
    parser.add_argument("--checkpoint-step", type=int, default=100)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--evaluation-output", type=Path, required=True)
    parser.add_argument("--verify-native-vision", action="store_true")
    parser.add_argument("--already-stopped", action="store_true")
    args = parser.parse_args()
    training_identity = process_identity(args.training_pid)
    monitor_identity = process_identity(args.monitor_pid)
    if not args.already_stopped and (training_identity is None or monitor_identity is None):
        raise RuntimeError("The named training and evaluation monitor must be running")
    if args.already_stopped and (training_identity is not None or monitor_identity is not None):
        raise RuntimeError("Already-stopped mode requires both named processes to have exited")
    checkpoint = args.checkpoint.resolve()
    status_path = checkpoint / "device_isolation_status.json"

    def status(phase, **details):
        """장치 접근 범위 변경의 현재 단계와 상세 내용을 상태 파일에 기록한다."""
        value = {"phase": phase, "old_training_pid": args.training_pid,
                 "checkpoint_step": args.checkpoint_step, "updated_unix": time.time(), **details}
        temporary = status_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, indent=2))
        temporary.replace(status_path)
        print(json.dumps(value), flush=True)

    try:
        status("waiting_for_complete_checkpoint", requested_device_ids=[0, 1, 2, 3])
        while True:
            if process_identity(args.training_pid) != training_identity:
                raise RuntimeError("Training exited before device isolation")
            try:
                manifest = json.loads((checkpoint / "manifest.json").read_text())
            except json.JSONDecodeError:
                time.sleep(1)
                continue
            if manifest.get("step", 0) >= args.checkpoint_step:
                generation = (checkpoint / "latest").resolve()
                saved = json.loads((generation / "manifest.json").read_text())
                if saved["step"] != manifest["step"] or not saved.get("vlm_unchanged"):
                    raise RuntimeError("Checkpoint generation is inconsistent")
                if not (generation / "trainer_state.pt").is_file():
                    raise RuntimeError("Checkpoint has no optimizer/RNG state")
                if saved["args"]["device_ids"] != [0, 1, 2, 3]:
                    raise RuntimeError("This transition requires the existing four-device mesh")
                break
            time.sleep(2)
        status("releasing_devices", saved_step=saved["step"])
        if not args.already_stopped:
            stop_owned(args.monitor_pid, monitor_identity, signal.SIGTERM)
            stop_owned(args.training_pid, training_identity, signal.SIGINT)
        # 종료 신호가 처리되기 전에 저장이 한 번 더 끝났을 수 있어 최신 저장 세트를 다시 읽는다.
        saved = json.loads((checkpoint / "latest/manifest.json").read_text())
        if not saved.get("vlm_unchanged"):
            raise RuntimeError("Latest checkpoint did not preserve the frozen VLM")
        environment = dict(os.environ, TT_VISIBLE_DEVICES="0,1,2,3")
        status("verifying_device_isolation", saved_step=saved["step"])
        with (checkpoint / "device_isolation_verification.log").open("w") as stream:
            subprocess.run([sys.executable, "-m", "tt_smolvla.verify_device_isolation"],
                           cwd=ROOT, env=environment, stdout=stream,
                           stderr=subprocess.STDOUT, timeout=180, check=True)
        options = saved["args"]
        native_verified = False
        if args.verify_native_vision:
            status("verifying_native_vision", saved_step=saved["step"], batch_size=options["batch_size"])
            with (checkpoint / "native_vision_verification.log").open("w") as stream:
                try:
                    result = subprocess.run(
                        [sys.executable, "-m", "tt_smolvla.verify_native_vision", "--checkpoint", str(checkpoint),
                         "--batch-size", str(options["batch_size"])], cwd=ROOT, env=environment,
                        stdout=stream, stderr=subprocess.STDOUT, timeout=600, check=False)
                    native_verified = result.returncode == 0
                    native_reason = f"exit code {result.returncode}"
                except subprocess.TimeoutExpired:
                    native_reason = "Native vision verification timed out"
            if not native_verified:
                status("native_candidate_rejected", reason=native_reason,
                       next_action="Resume the verified hybrid backend with four visible devices")
        # 저장 당시의 학습 설정을 그대로 이어받고 장치 접근 범위를 별도로 제한한다.
        command = [sys.executable, "-m", "tt_smolvla.train", "--resume", str(checkpoint),
                   "--output", str(checkpoint), "--suites", *options["suites"],
                   "--device-ids", "0", "1", "2", "3"]
        for name in ["steps", "batch_size", "lr", "seed", "precision", "joint_weight", "eef_weight",
                     "constraint_epsilon", "constraint_horizon", "physics_workers", "joint_scale",
                     "eef_scale", "save_every"]:
            command.extend(["--" + name.replace("_", "-"), str(options[name])])
        if options.get("task_ids"):
            command.extend(["--task-ids", *map(str, options["task_ids"])])
        if native_verified:
            command.append("--native-vision")
        with (ROOT / "outputs/posttrain_libero.log").open("a") as stream:
            training = subprocess.Popen(command, cwd=ROOT, env=environment,
                                        stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        (checkpoint / "training.pid").write_text(str(training.pid) + "\n")
        with (ROOT / "outputs/final_experiment_monitor.log").open("a") as stream:
            monitor = subprocess.Popen(
                [sys.executable, "-m", "tt_smolvla.finish_experiment", "--training-pid", str(training.pid),
                 "--target-step", str(options["steps"]), "--checkpoint", str(checkpoint),
                 "--output", str(args.evaluation_output.resolve()), "--episodes-per-task", "10",
                 "--evaluation-batch-size", "20"], cwd=ROOT, env=environment,
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        status("resumed_with_four_visible_devices", saved_step=saved["step"],
               training_pid=training.pid, monitor_pid=monitor.pid, command=command,
               native_vision_verified=native_verified,
               tt_visible_devices=environment["TT_VISIBLE_DEVICES"])
    except Exception as error:
        status("failed", error=f"{type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    main()
