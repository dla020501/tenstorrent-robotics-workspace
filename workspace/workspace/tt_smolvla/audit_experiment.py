"""최종 1,000 step 실험의 저장 자료를 검사하고 400회 평가 결과를 다시 집계한다.

결과 요약만 믿지 않고 개별 에피소드, 학습 로그, 장치 연산 기록과 가중치를 대조한다.
NPU 작업은 실행하지 않으며, 저장 모델은 CPU로 다시 읽어 동일성을 검사한다.
이 검사는 정해진 1,000 step·400회 평가 실험에 맞춰져 있다.
"""
import argparse
import hashlib
import json
import math
import os
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
LIMITS = dict(zip(SUITES, (220, 280, 300, 520), strict=True))
ACTION_PREFIXES = (
    "model.vlm_with_expert.lm_expert.", "model.state_proj.",
    "model.action_in_proj.", "model.action_out_proj.",
    "model.action_time_mlp_in.", "model.action_time_mlp_out.",
)


def require(condition, message):
    """검사 조건이 거짓이면 이유를 담은 오류를 발생시켜 감사를 중단한다."""
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    """JSON 파일 하나를 읽어 파이썬 객체로 바꾼다."""
    return json.loads(path.read_text())


def read_rows(path):
    """한 줄에 JSON 객체 하나가 저장된 JSONL 로그를 목록으로 읽는다."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def audit_rollouts(records, summary, suite_order):
    """전체 에피소드 식별자·프로토콜을 확인하고 전체·suite·작업별 성공 횟수를 다시 센다."""
    expected = {(suite, task, episode) for suite in SUITES
                for task in range(10) for episode in range(10)}
    observed = [(row["suite"], row["task_id"], row["episode"]) for row in records]
    # 4 suites × 10개 작업 × 10회 시도: 같은 에피소드 중복이나 누락이 없어야 한다.
    require(len(records) == 400 and set(observed) == expected,
            "Final evaluation requires exactly 400 unique expected episodes")
    require(summary["completed"] and summary["episodes"] == summary["expected_episodes"] == 400,
            "Final summary is incomplete")
    require(summary["base_seed"] == 42 and summary["action_horizon"] == 10
            and summary["denoising_steps"] == 10 and summary["max_steps"] == LIMITS
            and summary["settling_steps"] == 10 and summary["settling_action"] == [0.] * 7,
            "Evaluation protocol differs from the recorded experiment")
    wins = Counter()
    for row in records:
        suite, task, episode = row["suite"], row["task_id"], row["episode"]
        require(type(row["success"]) is bool, "Rollout success must be a simulator boolean")
        require(1 <= row["steps"] <= LIMITS[suite], "Rollout step count is outside the protocol")
        require(row["success"] or row["steps"] == LIMITS[suite], "Failed rollout stopped before its horizon")
        require(row["initial_state_index"] == episode, "Unexpected official initial-state index")
        seed = 42 + suite_order.index(suite) * 1_000_003 + task * 1009 + episode * 100_003
        require(row["env_and_noise_seed"] == seed, "Episode seed differs from the protocol")
        require(math.isfinite(row["wall_seconds"]) and row["wall_seconds"] > 0,
                "Invalid measured rollout duration")
        wins[(suite, task)] += int(row["success"])
    # 개별 성공 판정에서 다시 센 값을 summary.json의 보고값과 대조한다.
    total = sum(wins.values())
    require(summary["successes"] == total and summary["success_rate"] == total / 400,
            "Overall summary disagrees with individual rollout outcomes")
    rates = {}
    for suite in SUITES:
        saved = summary["per_suite"][suite]
        count = sum(wins[(suite, task)] for task in range(10))
        require(saved["episodes"] == 100 and saved["successes"] == count
                and saved["success_rate"] == count / 100,
                f"Suite summary disagrees with rollout outcomes: {suite}")
        for task in range(10):
            require(saved["per_task"][str(task)] == {"episodes": 10, "successes": wins[(suite, task)]},
                    f"Task summary disagrees with rollout outcomes: {suite}:{task}")
        rates[suite] = {"episodes": 100, "successes": count, "success_rate": count / 100}
    return {"episodes": 400, "successes": total, "success_rate": total / 400, "per_suite": rates}


def audit(checkpoint, evaluation, evidence):
    """학습·데이터·물리 제약·NPU 연산·평가 결과·저장 모델의 증거를 서로 대조한다."""
    generation = (checkpoint / "latest").resolve()
    manifest = read_json(generation / "manifest.json")
    args = manifest["args"]
    require(manifest["step"] == args["steps"] == 1000, "The 1,000-step training target is unfinished")
    require(manifest["vlm_unchanged"] and manifest["vlm_sha256_before"] == manifest["vlm_sha256_after"],
            "Frozen VLM identity changed")
    require(manifest["action_sha256_before"] != manifest["action_sha256_after"], "Action expert did not update")
    require(all(name.startswith(ACTION_PREFIXES) for name in manifest["trainable_names"]),
            "Training included parameters outside the action components")
    require(set(args["suites"]) == set(SUITES) and args["device_ids"] == [0, 1, 2, 3]
            and args["batch_size"] == 32 and args["seed"] == 42,
            "Training scope differs from the experiment")
    require(args["constraint_horizon"] == 10 and args["joint_weight"] == args["eef_weight"] == .1
            and args["joint_scale"] == .005 and args["eef_scale"] == .001
            and args["constraint_epsilon"] == .0001 and manifest["simulator_rollouts"] > 0,
            "Joint and end-effector simulation constraints are incomplete")
    tasks = {(suite, task) for suite in SUITES for task in range(10)}
    require({(row["suite"], row["task_id"]) for row in manifest["data"]["tasks"]} == tasks
            and manifest["data"]["episodes"] == 1800, "Training data does not cover all forty tasks")
    coverage = manifest["observed_training_task_counts"]
    require(all(coverage.get(f"{suite}:{task}", 0) > 0 for suite, task in tasks),
            "Some training tasks were never sampled")
    data = read_json(evidence / "verification_data_all.json")
    require(data["passed"] and data["episode_splits_disjoint"]
            and data["train"]["episodes"] == 1800 and data["validation"]["episodes"] == 200
            and data["stats"] == read_json(checkpoint / "stats.json"),
            "Data split or training-only normalization evidence disagrees")
    physics = read_json(evidence / "verification_physics_workers_10.json")
    require({row["suite"] for row in physics} == set(SUITES)
            and all(row["passed"] and row["horizon"] == 10
                    and row["gradient_max_difference"] <= 1e-7 for row in physics),
            "Ten-step simulator gradient verification is incomplete")
    isolation = read_json(evidence / "verification_device_isolation.json")
    require(isolation["passed"] and isolation["opened_device_ids"] == [0, 1, 2, 3],
            "Four-device ownership verification is incomplete")
    rows = read_rows(checkpoint / "train.jsonl")
    # 마지막 step만 보지 않고 1~1,000까지 연속된 실제 학습 기록이 있는지 확인한다.
    require([row["step"] for row in rows] == list(range(1, 1001)), "Training log has missing or duplicate steps")
    require(all(math.isfinite(row[key]) for row in rows for key in
                ("loss", "flow_matching_loss", "joint_loss", "eef_loss", "joint_rmse_rad", "eef_rmse_m")),
            "Training log contains nonfinite losses or physical errors")
    backend = manifest["backend"]
    require(backend["device_ids"] == [0, 1, 2, 3] and backend["num_devices"] == 4
            and backend["execution"] == "hybrid_ttnn_no_matmul_fallback"
            and all(backend["operation_calls"].get(key, 0) > 0
                    for key in ("forward", "backward_input", "backward_weight", "attention_backward")),
            "Final training lacks actual NPU forward/backward evidence")
    summary = read_json(evaluation / "summary.json")
    require(Path(summary["checkpoint"]).resolve() == generation, "Evaluation used a different checkpoint generation")
    identity = summary["checkpoint_identity"]
    require(identity["training_step"] == 1000
            and identity["policy_sha256"] == manifest["policy_sha256_after"]
            and identity["vlm_sha256"] == manifest["vlm_sha256_after"]
            and identity["action_expert_sha256"] == manifest["action_sha256_after"],
            "Evaluation weights disagree with the final training weights")
    stats_digest = hashlib.sha256((checkpoint / "stats.json").read_bytes()).hexdigest()
    require(summary["normalization_sha256"] == stats_digest, "Evaluation normalization changed")
    result = audit_rollouts(read_rows(evaluation / "rollouts.jsonl"), summary, args["suites"])
    eval_backend = summary["backend"]
    require(eval_backend["device_ids"] == [0, 1, 2, 3] and eval_backend["num_devices"] == 4
            and eval_backend["execution"] == "hybrid_ttnn_no_matmul_fallback"
            and all(eval_backend["operation_calls"].get(key, 0) > 0
                    for key in ("forward", "attention_forward", "frozen_vision_sdpa")),
            "Evaluation lacks actual four-device NPU inference evidence")
    from .evaluate import wilson
    for actual, reported in [(wilson(result["successes"], 400), summary["success_rate_ci95_wilson"]),
                             *[(wilson(row["successes"], 100), summary["per_suite"][suite]["success_rate_ci95_wilson"])
                               for suite, row in result["per_suite"].items()]]:
        require(all(abs(a - b) < 1e-12 for a, b in zip(actual, reported, strict=True)),
                "Reported confidence interval disagrees with outcomes")
    import torch
    from .model import load_policy, parameter_digest
    torch.set_num_threads(4)
    # 메타데이터의 해시만 비교하지 않고 실제 모델 파일을 다시 읽어 검증한다.
    policy = load_policy(generation / "pretrained_model")
    require(parameter_digest(policy) == identity["policy_sha256"], "Saved policy reload changed its identity")
    require(not any(p.requires_grad for p in policy.model.vlm_with_expert.vlm.parameters()), "Reloaded VLM is trainable")
    require(sum(p.numel() for p in policy.parameters() if p.requires_grad) == manifest["trainable_parameter_count"],
            "Reloaded action trainability differs from training")
    return {"passed": True, "checked_utc": datetime.now(timezone.utc).isoformat(),
            "training_step": 1000, "checkpoint": str(generation), "evaluation": str(evaluation),
            "checkpoint_identity": identity, "normalization_sha256": stats_digest,
            "execution": backend["execution"], "success_rate_ci95_wilson": summary["success_rate_ci95_wilson"],
            **result}


def main():
    """선택적으로 평가 종료를 기다린 뒤 감사를 수행하고 통과·실패 상태를 기록한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, default=Path("outputs"))
    parser.add_argument("--output", type=Path, default=Path("outputs/final_audit.json"))
    parser.add_argument("--wait-for-monitor", type=int,
                        help="Wait for this evaluation-monitor PID before reading final evidence")
    args = parser.parse_args()
    status_path = args.output.with_suffix(".status.json")

    def status(phase, **details):
        """감사 단계와 갱신 시각을 상태 파일에 기록한다."""
        record = {"phase": phase, "audit_pid": os.getpid(),
                  "updated_utc": datetime.now(timezone.utc).isoformat(), **details}
        temporary = status_path.with_suffix(".pending")
        temporary.write_text(json.dumps(record, indent=2))
        temporary.replace(status_path)
        print(json.dumps(record), flush=True)

    try:
        if args.wait_for_monitor is not None:
            from .isolate_training import process_identity
            identity = process_identity(args.wait_for_monitor)
            if identity is not None:
                command = Path(f"/proc/{args.wait_for_monitor}/cmdline").read_bytes()
                require(b"tt_smolvla.finish_experiment" in command,
                        "The selected PID is not an experiment evaluation monitor")
            next_heartbeat = 0
            while identity is not None and process_identity(args.wait_for_monitor) == identity:
                if time.monotonic() >= next_heartbeat:
                    status("waiting_for_evaluation", monitor_pid=args.wait_for_monitor,
                           monitor_process_identity=identity)
                    next_heartbeat = time.monotonic() + 60
                time.sleep(10)
        status("auditing")
        result = audit(args.checkpoint.resolve(), args.evaluation.resolve(), args.evidence.resolve())
        temporary = args.output.with_suffix(".pending")
        temporary.write_text(json.dumps(result, indent=2))
        temporary.replace(args.output)
        status("passed", episodes=result["episodes"], successes=result["successes"],
               success_rate=result["success_rate"])
        print(json.dumps(result, indent=2))
    except (RuntimeError, OSError, KeyError, ValueError) as error:
        status("failed", reason=str(error))
        raise


if __name__ == "__main__":
    main()
