"""LIBERO 시연 데이터를 읽고, 현재 관측에 대응하는 미래 행동을 학습 배치로 만든다.

에피소드는 로봇이 한 작업을 수행한 전체 기록이고, chunk는 연속된 행동 묶음이다.
원본 HDF5의 obs[t]는 action[t]를 실행한 뒤의 관측이다.
따라서 obs[t]를 입력으로 줄 때 정답 행동은 action[t+1]부터 시작해야 한다.
시뮬레이션도 같은 시점인 states[t+1]에서 시작해 이후 관절·손끝 상태를 비교한다.
각 작업의 시연 50개 중 앞 45개는 학습, 뒤 5개는 검증에 사용한다.
"""
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch

from .runtime import DATA


@dataclass
class Episode:
    """시연 한 회의 행동·상태 배열과 원본 영상 파일 위치를 묶는다."""
    file: Path
    name: str
    task_id: int
    instruction: str
    actions: np.ndarray
    proprio: np.ndarray
    joints: np.ndarray
    eef: np.ndarray
    states: np.ndarray
    suite: str
    model_xml: str


class LiberoData:
    """에피소드 단위로 데이터를 나누고 관측·미래 행동의 시점을 맞추는 로더."""
    def __init__(self, suite="libero_spatial", split="train", task_ids=None, seed=42):
        """선택한 작업의 시연을 읽고 시뮬레이터 상태와 관절 관측의 시간 정렬을 검사한다."""
        from libero.libero import benchmark

        suites = [suite] if isinstance(suite, str) else list(suite)
        if not suites or len(set(suites)) != len(suites):
            raise ValueError("Select at least one suite, without duplicates")
        self.suite = ",".join(suites)
        self.rng = np.random.default_rng(seed)
        self.episodes = []
        tasks = []
        alignment_errors = []
        for suite_name in suites:
            task_suite = benchmark.get_benchmark_dict()[suite_name](task_order_index=0)
            ids = list(range(task_suite.n_tasks)) if task_ids is None else task_ids
            for task_id in ids:
                task = task_suite.get_task(task_id)
                path = DATA / "libero" / suite_name / f"{Path(task.bddl_file).stem}_demo.hdf5"
                with h5py.File(path, "r") as handle:
                    demos = sorted(handle["data"], key=lambda key: int(key.split("_")[-1]))
                    # 같은 시연의 앞뒤 프레임이 학습·검증 양쪽에 섞이지 않도록 통째로 나눈다.
                    cutoff = int(len(demos) * 0.9)
                    chosen = demos[:cutoff] if split == "train" else demos[cutoff:]
                    tasks.append({"suite": suite_name, "task_id": task_id, "episodes": len(chosen)})
                    for name in chosen:
                        demo = handle["data"][name]
                        obs = demo["obs"]
                        actions = demo["actions"][:].astype(np.float32)
                        joints = obs["joint_states"][:].astype(np.float32)
                        eef = obs["ee_states"][:].astype(np.float32)
                        proprio = np.concatenate([eef, obs["gripper_states"][:]], axis=-1).astype(np.float32)
                        states = demo["states"][:].astype(np.float64)
                        # 관측 obs[t]의 관절각이 states[t+1]과 같은지 확인해 한 칸 이동을 검증한다.
                        error = float(np.max(np.abs(states[1:, 1:8] - joints[:-1])))
                        alignment_errors.append(error)
                        if error > 1e-5:
                            raise ValueError(f"Unexpected HDF5 time alignment: {path}:{name}, joint error {error}")
                        self.episodes.append(Episode(path, name, task_id, task.language, actions,
                                                     proprio, joints, eef, states, suite_name,
                                                     str(demo.attrs["model_file"])))
        if not self.episodes:
            raise ValueError("No demonstrations selected")
        self.summary = {"suite": self.suite, "suites": suites, "split": split, "tasks": tasks,
                        "episodes": len(self.episodes),
                        "frames": sum(len(e.actions) - 1 for e in self.episodes),
                        "causal_shift": 1, "max_joint_alignment_error": max(alignment_errors)}

    def statistics(self):
        """선택된 에피소드의 상태·행동 평균과 표준편차를 정규화용으로 계산한다."""
        state = np.concatenate([episode.proprio[:-1] for episode in self.episodes])
        action = np.concatenate([episode.actions[1:] for episode in self.episodes])
        # 거의 움직이지 않는 좌표도 0으로 나누지 않도록 표준편차 하한을 둔다.
        return {"state_mean": state.mean(0).tolist(), "state_std": np.maximum(state.std(0), 1e-5).tolist(),
                "action_mean": action.mean(0).tolist(), "action_std": np.maximum(action.std(0), 1e-5).tolist()}

    def sample(self, batch_size, chunk_size, constraint_horizon=1):
        """무작위 시연·시점에서 배치를 만든다.

        행동은 [배치, chunk_size, 7], 관절 궤적은 [배치, constraint_horizon, 7]이다.
        끝을 넘어선 행동은 마지막 값으로 채우되 action_is_pad로 손실 계산에서 제외한다.
        """
        if not 1 <= constraint_horizon <= chunk_size:
            raise ValueError("Constraint horizon must fit the action chunk")
        rows = []
        for _ in range(batch_size):
            episode = self.episodes[int(self.rng.integers(len(self.episodes)))]
            t = int(self.rng.integers(len(episode.actions) - 1))
            # 예: obs[10]을 보고 action[11], action[12], ...을 예측하도록 정답을 구성한다.
            indices = np.arange(t + 1, t + 1 + chunk_size)
            # 부족한 끝부분은 채우되 pad=True로 표시하여 실제 행동처럼 학습하지 않는다.
            pad = indices >= len(episode.actions)
            indices = np.minimum(indices, len(episode.actions) - 1)
            with h5py.File(episode.file, "r") as handle:
                obs = handle["data"][episode.name]["obs"]
                # OpenGL 영상의 위아래 방향을 맞춘다. 평가 때도 똑같이 뒤집어야 한다.
                image = obs["agentview_rgb"][t][::-1].copy()
                wrist = obs["eye_in_hand_rgb"][t][::-1].copy()
            # sim_state는 현재 관측 시점, *_trajectory는 앞으로 행동한 뒤 비교할 정답이다.
            rows.append({"state": episode.proprio[t], "image": image, "image2": wrist,
                         "action": episode.actions[indices], "action_is_pad": pad,
                         "task": episode.instruction, "task_id": episode.task_id,
                         "sim_state": episode.states[t + 1],
                         "joint_target": episode.joints[t + 1], "eef_target": episode.eef[t + 1, :3],
                         "joint_trajectory": episode.joints[indices[:constraint_horizon]],
                         "eef_trajectory": episode.eef[indices[:constraint_horizon], :3],
                         "suite": episode.suite,
                         "model_xml": episode.model_xml,
                         "demo": episode.name, "frame": t})
        result = {key: torch.from_numpy(np.stack([row[key] for row in rows]))
                  for key in ["state", "image", "image2", "action", "action_is_pad", "joint_target", "eef_target",
                              "joint_trajectory", "eef_trajectory"]}
        for key in ["task", "task_id", "sim_state", "demo", "frame", "suite", "model_xml"]:
            result[key] = [row[key] for row in rows]
        return result


class BatchProcessor:
    """원시 배치를 SmolVLA 입력 키·영상 차원 순서·정규화 규격으로 바꾼다."""
    def __init__(self, policy, stats):
        """정책의 토크나이저와 학습 데이터에서 구한 정규화 통계를 준비한다."""
        self.config = policy.config
        self.tokenizer = policy.model.vlm_with_expert.processor.tokenizer
        self.stats = stats
        self.state_mean = torch.tensor(stats["state_mean"])
        self.state_std = torch.tensor(stats["state_std"])
        self.action_mean = torch.tensor(stats["action_mean"])
        self.action_std = torch.tensor(stats["action_std"])

    def __call__(self, raw):
        """문장을 토큰화하고 상태·행동을 표준화하며 영상을 [배치, 채널, 높이, 너비]로 바꾼다."""
        # 문장 길이를 맞추고, 실제 토큰과 채움용 토큰을 구분할 마스크도 만든다.
        tokens = self.tokenizer([text.rstrip() + "\n" for text in raw["task"]],
                                padding="max_length", truncation=True,
                                max_length=self.config.tokenizer_max_length,
                                return_tensors="pt")
        batch = {"observation.state": (raw["state"].float() - self.state_mean) / self.state_std,
                 "observation.language.tokens": tokens["input_ids"],
                 "observation.language.attention_mask": tokens["attention_mask"].bool()}
        for key in ["image", "image2"]:
            # [B, H, W, C] → [B, C, H, W], 픽셀 범위 0~255 → 0~1.
            batch[f"observation.images.{key}"] = raw[key].permute(0, 3, 1, 2).float() / 255
        if "action" in raw:
            # 학습 배치에는 정답 행동이 있지만, 실제 추론 배치에는 정답 행동이 없다.
            batch["action"] = (raw["action"].float() - self.action_mean) / self.action_std
            batch["action_is_pad"] = raw["action_is_pad"]
        return batch

    def unnormalize(self, actions):
        """모델의 정규화된 행동에서 실제 제어에 쓰는 7개 값을 원래 크기로 되돌린다."""
        return actions[..., :7] * self.action_std + self.action_mean
