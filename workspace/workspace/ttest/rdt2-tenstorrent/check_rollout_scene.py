"""Positive control using ACT's scripted policy on the same seed and physics scene."""

import json
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from scripted_policy import PickAndTransferPolicy

from rollout import mocap_targets, reset, reward


def evaluate_control(seed):
    root = Path(__file__).resolve().parent
    model = mj.MjModel.from_xml_path(str(root / "aloha_assets/bimanual_viperx_ee_transfer_cube.xml"))
    data = reset(model, seed)
    # A zero relative rotation/translation should hold the *measured* link pose.
    # Shift only the right hand forward along the policy approach axis.
    rest = np.tile([0, 0, 0, 1, 0, 0, 0, 1, 0, 0.088], (1, 2))
    moved = rest.copy()
    moved[0, 2] += 0.01
    hold = mocap_targets(model, data, rest)[0]
    step = mocap_targets(model, data, moved)[0]
    np.testing.assert_allclose(hold[0], step[0], atol=1e-8)
    expected_delta = 0.01 * data.body("vx300s_right/gripper_link").xmat.reshape(3, 3)[:, 0]
    np.testing.assert_allclose(step[1, :3] - hold[1, :3], expected_delta, atol=1e-8)
    for i, side in enumerate(("left", "right")):
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, hold[i, 3:7])
        np.testing.assert_allclose(
            hold[i, :3] + rotation.reshape(3, 3) @ model.eq_data[i, 3:6],
            data.body(f"vx300s_{side}/gripper_link").xpos,
            atol=1e-8,
        )
    ts = SimpleNamespace(
        observation={
            "mocap_pose_left": np.r_[data.mocap_pos[0], data.mocap_quat[0]],
            "mocap_pose_right": np.r_[data.mocap_pos[1], data.mocap_quat[1]],
            "env_state": data.joint("red_box_joint").qpos.copy(),
        }
    )
    scripted = PickAndTransferPolicy()
    rewards = []
    for _ in range(400):  # ACT's scripted expert is defined at 50 Hz.
        target = np.asarray(scripted(ts)).reshape(2, 8)
        data.mocap_pos[:] = target[:, :3]
        data.mocap_quat[:] = target[:, 3:7]
        left, right = 0.01844 + target[:, 7] * (0.058 - 0.01844)
        data.ctrl[:] = [left, -left, right, -right]
        mj.mj_step(model, data, nstep=10)
        mj.mj_forward(model, data)
        rewards.append(reward(model, data))
    report = {
        "controller": "ACT PickAndTransferPolicy",
        "seed": seed,
        "max_reward": max(rewards),
        "first_step_per_reward": {r: rewards.index(r) + 1 for r in sorted(set(rewards))},
        "success": 4 in rewards,
        "identity_and_forward_action_checks": "passed",
    }
    print(report)
    return report


def main():
    reports = [evaluate_control(seed) for seed in (42, 0, 1, 2, 3, 4)]
    out = Path(__file__).resolve().parent / "results/rollout"
    out.mkdir(parents=True, exist_ok=True)
    (out / "scene_control.json").write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
