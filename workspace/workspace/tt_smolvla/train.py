"""VLM을 고정하고 SmolVLA의 행동 예측 부분만 추가 학습하는 실행 파일.

흐름: 시연 배치 준비 → NPU를 사용하는 모델 계산 → CPU 물리 시뮬레이션
      → 행동 학습 손실 + 관절·손끝 오차 → 역전파 → CPU AdamW 갱신 → 저장.
여기서 step은 optimizer로 가중치를 한 번 갱신한 횟수이다.
--steps는 재개 후 더 수행할 횟수가 아니라, 처음부터 합산한 최종 목표 step이다.
"""
import argparse
import json
import os
import random
import signal
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .constraints import ConstraintSimulator, trajectory_loss
from .data import BatchProcessor, LiberoData
from .model import load_policy, parameter_digest
from .runtime import DATA, ROOT
from .tt_backend import TTBackend, install_ttnn


def main():
    """실행 옵션을 확인하고 데이터 준비부터 학습·검증·저장까지 수행한다."""
    # 백그라운드 실행에서 무시되었을 수 있는 SIGINT를 복구해 정상 정리가 가능하게 한다.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    checkpoint_requested = False

    def request_checkpoint(_signum, _frame):
        """신호 수신 시 저장 요청만 표시하고, 실제 저장은 optimizer 갱신 직후에 한다."""
        nonlocal checkpoint_requested
        checkpoint_requested = True

    signal.signal(signal.SIGUSR1, request_checkpoint)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--suites", nargs="+", choices=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--device-ids", type=int, nargs="+")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/posttrain_spatial")
    parser.add_argument("--joint-weight", type=float, default=0.1)
    parser.add_argument("--eef-weight", type=float, default=0.1)
    parser.add_argument("--constraint-epsilon", type=float, default=0.0001)
    parser.add_argument("--constraint-horizon", type=int, default=10)
    # 물리 계산용 CPU 프로세스 수이다. NPU 칩 수는 --device-ids로 따로 정한다.
    parser.add_argument("--physics-workers", type=int, default=0)
    parser.add_argument("--joint-scale", type=float, default=0.005)
    parser.add_argument("--eef-scale", type=float, default=0.001)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--task-ids", type=int, nargs="+")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--native-vision", action="store_true")
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.save_every < 1:
        raise ValueError("Steps, batch size and checkpoint interval must be positive")
    if args.joint_weight <= 0 or args.eef_weight <= 0:
        raise ValueError("Both trajectory constraints must have positive weights")
    if min(args.joint_scale, args.eef_scale, args.constraint_epsilon) <= 0:
        raise ValueError("Physical scales and finite difference epsilon must be positive")
    args.suites = args.suites or [args.suite]
    args.device_ids = args.device_ids or [args.device_id]
    if args.batch_size % len(args.device_ids):
        raise ValueError("Batch size must divide across the selected NPU devices")
    resumed = None
    resume_checkpoint = None
    if args.resume:
        resume_checkpoint = (args.resume / "latest").resolve() if (args.resume / "latest").exists() else args.resume
        resumed = json.loads((resume_checkpoint / "manifest.json").read_text())
        # 목표를 이미 달성했으면 데이터를 읽거나 NPU를 열기 전에 종료한다.
        if resumed["step"] >= args.steps:
            print(json.dumps({"phase": "training_already_complete", "saved_step": resumed["step"],
                              "target_step": args.steps, "checkpoint": str(resume_checkpoint.resolve())}), flush=True)
            return
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "manifest.json").exists() and args.resume is None:
        raise FileExistsError("Use a fresh training output directory, or resume its checkpoint")
    data = LiberoData(args.suites, task_ids=args.task_ids, seed=args.seed)
    stats = data.statistics()
    if args.resume:
        # 같은 가중치라도 정규화나 손실 설정이 달라지면 같은 실험의 재개가 아니다.
        if stats != json.loads((args.resume / "stats.json").read_text()):
            raise ValueError("Resume requires identical data normalization statistics")
        for key in ["suites", "batch_size", "seed", "lr", "joint_weight", "eef_weight",
                    "constraint_horizon", "joint_scale", "eef_scale", "constraint_epsilon"]:
            if resumed["args"].get(key) != getattr(args, key):
                raise ValueError(f"Resume configuration differs at {key}")
    policy = load_policy(resume_checkpoint / "pretrained_model" if resume_checkpoint else None)
    if not 1 <= args.constraint_horizon <= policy.config.chunk_size:
        raise ValueError("Constraint horizon must fit the action chunk")
    processor = BatchProcessor(policy, stats)
    vlm = policy.model.vlm_with_expert.vlm
    vlm_before = parameter_digest(vlm)
    trainable = {name: p for name, p in policy.named_parameters() if p.requires_grad}
    action_before = parameter_digest(policy.model.vlm_with_expert.lm_expert)
    # AdamW는 CPU에서 행동 관련 파라미터만 갱신한다. VLM은 이 목록에 들어가지 않는다.
    optimizer = torch.optim.AdamW(list(trainable.values()), lr=args.lr,
                                 betas=(0.9, 0.95), weight_decay=1e-10)
    backend = TTBackend(args.device_id, args.precision, device_ids=args.device_ids)
    simulator = ConstraintSimulator(args.suites, epsilon=args.constraint_epsilon, workers=args.physics_workers)
    converted = install_ttnn(policy, backend)
    if args.native_vision:
        from .native_vision import install_native_vision

        install_native_vision(policy, backend)
    start_step = 0
    if args.resume:
        state = torch.load(resume_checkpoint / "trainer_state.pt", weights_only=False)
        if state["step"] != resumed["step"]:
            raise ValueError("Manifest and optimizer checkpoint steps differ")
        optimizer.load_state_dict(state["optimizer"])
        start_step = state["step"]
        # 모델의 잡음 생성과 데이터 샘플링 난수 상태를 모두 복원한다.
        torch.set_rng_state(state["torch_rng"])
        data.rng.bit_generator.state = state["data_rng"]
    manifest = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "data": data.summary, "vlm_sha256_before": vlm_before,
                "action_sha256_before": action_before,
                "trainable_parameter_count": sum(p.numel() for p in trainable.values()),
                "trainable_names": list(trainable), "converted_modules": converted,
                "loss": f"flow_matching + joint_weight * joint_mse/({args.joint_scale} rad)^2 + eef_weight * eef_mse/({args.eef_scale} m)^2",
                "constraint_horizon": f"all {args.constraint_horizon} executed actions at 20 Hz; central-difference MuJoCo trajectory VJPs"}
    if resumed is not None:
        if resumed["vlm_sha256_before"] != vlm_before:
            raise ValueError("Frozen VLM identity changed on resume")
        if resumed["action_sha256_after"] != action_before:
            raise ValueError("Action expert checkpoint identity changed on resume")
        manifest["action_sha256_before"] = resumed["action_sha256_before"]
        manifest["resumed_at_step"] = start_step
    task_counts = Counter(resumed.get("observed_training_task_counts", {}) if resumed else {})
    manifest["task_coverage_start_step"] = resumed.get("task_coverage_start_step", start_step) if resumed else 0
    provenance = DATA / "libero/provenance.json"
    if provenance.is_file():
        manifest["provenance"] = json.loads(provenance.read_text())
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (args.output / "stats.json").write_text(json.dumps(stats, indent=2))
    captured = {}
    # 모델의 마지막 행동층 출력을 꺼내 물리 손실용 행동 추정에 사용한다.
    # detach하지 않으므로 물리 손실의 기울기가 행동 모델까지 이어진다.
    hook = policy.model.action_out_proj.register_forward_hook(
        lambda _module, _inputs, output: captured.update(velocity=output))
    policy.train()

    def save(step):
        """동일 step의 모델·optimizer·난수 상태·검증 정보를 한 저장 세트로 게시한다."""
        # 임시 폴더에 저장 세트를 완성한 뒤 latest 링크를 한 번에 교체한다.
        # 저장 도중 중단되어도 서로 다른 step의 모델과 optimizer가 섞이지 않게 한다.
        checkpoint_root = args.output / "checkpoints"
        checkpoint_root.mkdir(exist_ok=True)
        staged = Path(tempfile.mkdtemp(prefix=".pending_", dir=checkpoint_root))
        policy.save_pretrained(staged / "pretrained_model")
        torch.save({"optimizer": optimizer.state_dict(), "step": step,
                    "torch_rng": torch.get_rng_state(), "data_rng": data.rng.bit_generator.state},
                   staged / "trainer_state.pt")
        vlm_after = parameter_digest(vlm)
        if vlm_after != vlm_before:
            raise RuntimeError("Frozen VLM weights changed")
        manifest.update(step=step, vlm_sha256_after=vlm_after, vlm_unchanged=True,
                        action_sha256_after=parameter_digest(policy.model.vlm_with_expert.lm_expert),
                        policy_sha256_after=parameter_digest(policy),
                        observed_training_task_counts=dict(task_counts),
                        backend=backend.statistics(), simulator_rollouts=simulator.rollout_count)
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2))
        destination = checkpoint_root / f"step_{step:06d}"
        staged.rename(destination)
        temporary = args.output / ".latest_pending"
        temporary.symlink_to(destination.relative_to(args.output), target_is_directory=True)
        os.replace(temporary, args.output / "latest")
        for filename in ["pretrained_model", "trainer_state.pt"]:
            link = args.output / filename
            if not link.exists():
                link.symlink_to(Path("latest") / filename, target_is_directory=filename == "pretrained_model")
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))

    try:
        for step in range(start_step + 1, args.steps + 1):
            start = time.perf_counter()
            # 1. 현재 영상·상태·지시문과 이후 정답 행동 묶음을 뽑아 모델 입력으로 바꾼다.
            raw = data.sample(args.batch_size, policy.config.chunk_size, args.constraint_horizon)
            batch = processor(raw)
            actions = policy.prepare_action(batch)
            noise = torch.randn_like(actions)
            timestep = policy.model.sample_time(args.batch_size, "cpu")
            optimizer.zero_grad(set_to_none=True)
            # 2. flow matching: 정답 행동과 잡음을 잇는 방향을 모델이 맞추도록 학습한다.
            matching_loss, _ = policy(batch, noise=noise, time=timestep)
            # t=0은 정답 행동 a, t=1은 잡음 z이다: x_t=(1-t)*a+t*z.
            # 모델이 예측한 속도 v≈z-a를 이용해 a≈x_t-t*v로 행동을 추정한다.
            x_t = (1 - timestep[:, None, None]) * actions + timestep[:, None, None] * noise
            estimated_actions = x_t - timestep[:, None, None] * captured.pop("velocity")
            # 3. 실제로 실행할 앞부분만 원래 행동 크기로 되돌려 시뮬레이터에 넣는다.
            # 기본값은 50개 예측 중 앞 10개이며, 행동은 환경 범위 [-1, 1]로 제한한다.
            executed_actions = processor.unnormalize(estimated_actions[:, :args.constraint_horizon]).clamp(-1, 1)
            predicted_state = simulator.differentiable_trajectory(
                executed_actions, raw["task_id"], raw["sim_state"], raw["suite"], raw["model_xml"])
            joint_loss, eef_loss, physical = trajectory_loss(
                predicted_state, raw["joint_trajectory"], raw["eef_trajectory"],
                joint_scale=args.joint_scale, eef_scale=args.eef_scale,
                mask=~raw["action_is_pad"][:, :args.constraint_horizon])
            # 4. 행동 학습 손실과 관절·손끝 오차를 가중합한다.
            # 물리 오차를 줄이도록 유도하는 손실이며, 제약을 반드시 만족한다는 보장은 아니다.
            loss = matching_loss + args.joint_weight * joint_loss + args.eef_weight * eef_loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at step {step}")
            # 5. CPU 시뮬레이션의 중앙 차분과 NPU 행렬 역전파를 거쳐 모델 기울기를 구한다.
            loss.backward()
            if any(p.grad is not None for p in vlm.parameters()):
                raise RuntimeError("A frozen VLM parameter received a gradient")
            grad_norm = torch.nn.utils.clip_grad_norm_(list(trainable.values()), 10.0, error_if_nonfinite=True)
            optimizer.step()
            # 6. 갱신이 끝난 뒤에만 로그와 저장을 수행해 step 번호와 가중치를 맞춘다.
            batch_tasks = Counter(f"{suite}:{int(task)}" for suite, task in zip(raw["suite"], raw["task_id"], strict=True))
            task_counts.update(batch_tasks)
            row = {"step": step, "loss": float(loss.detach()), "flow_matching_loss": float(matching_loss.detach()),
                   "joint_loss": float(joint_loss.detach()), "eef_loss": float(eef_loss.detach()),
                   "grad_norm": float(grad_norm), "seconds": time.perf_counter() - start,
                   "task_sample_counts": dict(batch_tasks), **physical}
            with (args.output / "train.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            if checkpoint_requested or step % args.save_every == 0 or step == args.steps:
                save(step)
                checkpoint_requested = False
    finally:
        hook.remove()
        simulator.close()
        backend.close()


if __name__ == "__main__":
    main()
