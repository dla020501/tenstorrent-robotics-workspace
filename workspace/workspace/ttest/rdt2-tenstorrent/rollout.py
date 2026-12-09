"""Paired closed-loop RDT2-FM simulation on ACT's bimanual TransferCube scene."""

import csv
import hashlib
import json
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
import ttnn
from models.normalizer import LinearNormalizer
from PIL import Image, ImageDraw

from compare_expert import load_expert
from policy import RDT2FM
from vlm import prepare_observation


def transform(rotation, position):
    matrix = np.eye(4)
    matrix[:3, :3] = rotation.reshape(3, 3)
    matrix[:3, 3] = position
    return matrix


def link_pose(data, side):
    link = data.body(f"vx300s_{side}/gripper_link")
    return transform(link.xmat, link.xpos)


def reset(model, seed):
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    data.qpos[[6, 7, 14, 15]] = [0.02239, -0.02239] * 2
    data.joint("red_box_joint").qpos[:3] = np.random.default_rng(seed).uniform(
        [0, 0.4, 0.05], [0.2, 0.6, 0.05]
    )
    data.mocap_pos[:] = [[-0.31718881, 0.5, 0.29525084], [0.31718881, 0.49999888, 0.29525084]]
    data.mocap_quat[:] = [1, 0, 0, 0]
    data.ctrl[:] = [0.01844, -0.01844] * 2
    mj.mj_forward(model, data)
    return data


def reward(model, data):
    touched = set()
    box = model.geom("red_box").id
    for c in data.contact:
        if c.geom1 == box:
            touched.add(c.geom2)
        if c.geom2 == box:
            touched.add(c.geom1)
    off_table = model.geom("table").id not in touched
    if model.geom("vx300s_left/10_left_gripper_finger").id in touched:
        return 3 + int(off_table)
    if model.geom("vx300s_right/10_right_gripper_finger").id in touched:
        return 1 + int(off_table)
    return 0


def mocap_targets(model, data, actions):
    """Convert chunk-relative UMI poses to the ACT weld's world mocap targets."""
    # In gripper-link axes, jaw opening is -Y, local down is -Z and approach is +X.
    # The nominal fingertip centre is the ACT calibration site, 15 cm ahead of the link.
    link_from_tcp = transform(np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]]), [0.15, 0, 0])
    # inv(tracker_from_tcp) @ tracker_from_policy from RDT2 real_inference_util.
    tcp_from_policy = transform(np.eye(3), [0, 0.078 - 0.070261, -0.026705 - 0.272602])
    link_from_policy = link_from_tcp @ tcp_from_policy
    targets = np.empty((len(actions), 2, 8))
    for arm, side in enumerate(("left", "right")):
        part = actions[:, 10:20] if arm == 0 else actions[:, :10]
        world_from_policy = link_pose(data, side) @ link_from_policy
        # MuJoCo stores the zero-configuration weld offset from mocap body to link.
        weld = model.eq_data[arm]
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, weld[6:10])
        mocap_from_link = transform(rotation, weld[3:6])
        policy_from_mocap = np.linalg.inv(link_from_policy) @ np.linalg.inv(mocap_from_link)
        for i, row in enumerate(part):
            x = row[3:6] / np.linalg.norm(row[3:6])
            y = row[6:9] - (x @ row[6:9]) * x
            y /= np.linalg.norm(y)
            relative = transform(np.column_stack((x, y, np.cross(x, y))), row[:3])
            target = world_from_policy @ relative @ policy_from_mocap
            targets[i, arm, :3] = target[:3, 3]
            mj.mju_mat2Quat(targets[i, arm, 3:7], target[:3, :3].flatten())
            fraction = np.clip(row[9] / 0.088, 0, 1)
            targets[i, arm, 7] = 0.01844 + fraction * (0.058 - 0.01844)
    assert np.isfinite(targets).all()
    return targets


def render(renderer, data, camera):
    renderer.update_scene(data, camera=camera)
    return Image.fromarray(renderer.render())


def cpu_action(policy, expert, normalizer, images, prompt, state, noise):
    inputs = prepare_observation(policy.processor, *images, prompt)
    output = policy.encoder.qwen(**inputs, use_cache=True)
    cache = [output.past_key_values[i] for i in policy.expert.config["selected_layers"]]
    actions = expert.predict_action(
        state_tokens=state,
        noisy_action=noise,
        lang_kv_cache=cache,
        lang_attn_mask=inputs.attention_mask.bool(),
    )
    return normalizer.unnormalize(actions)[0]


@torch.inference_mode()
def main():
    torch.set_num_threads(12)
    root = Path(__file__).resolve().parent
    out = root / "results" / "rollout"
    out.mkdir(parents=True, exist_ok=True)
    model = mj.MjModel.from_xml_path(str(root / "aloha_assets/bimanual_viperx_ee_transfer_cube.xml"))
    for side in ("left", "right"):
        model.cam_fovy[model.camera(f"{side}_wrist").id] = 85
    seed = 42
    prompt = "Pick up the red cube with the right gripper and hand it to the left gripper."
    envs = [reset(model, seed), reset(model, seed)]
    assert np.array_equal(envs[0].qpos, envs[1].qpos)
    state = torch.zeros(1, 1, 20)  # Published RDT2-FM deployment uses a zero proprioceptive input.
    rng = torch.Generator().manual_seed(seed)
    expert, _, _ = load_expert()
    normalizer = LinearNormalizer.load(str(root / "checkpoints/normalizer.pt"))["action"]
    device = ttnn.open_device(device_id=0)
    try:
        policy = RDT2FM(device, root / "checkpoints")
        chunks, steps = [], []
        history = []
        frames = []
        with mj.Renderer(model, 224, 224) as camera:
            for chunk in range(25):
                images = [[render(camera, data, f"{s}_wrist") for s in ("left", "right")] for data in envs]
                hashes = [
                    hashlib.sha256(b"".join(img.tobytes() for img in pair)).hexdigest() for pair in images
                ]
                if chunk == 0:
                    assert hashes[0] == hashes[1]
                    Image.fromarray(np.concatenate([np.asarray(im) for im in images[1]], axis=1)).save(
                        out / "initial_wrist_views.png"
                    )
                noise = torch.randn(1, 24, 20, generator=rng)
                cpu = cpu_action(policy, expert, normalizer, images[0], prompt, state, noise)
                npu = policy.predict_action(*images[1], prompt, state, noise)
                shadow = (
                    cpu
                    if hashes[0] == hashes[1]
                    else cpu_action(policy, expert, normalizer, images[1], prompt, state, noise)
                )
                raw = torch.stack([cpu, npu, shadow])
                assert raw.shape == (3, 24, 20) and torch.isfinite(raw).all()
                history.append(raw.numpy().copy())
                diff = (shadow - npu).abs()
                chunks.append(
                    {
                        "chunk": chunk,
                        "cpu_observation": hashes[0],
                        "npu_observation": hashes[1],
                        "same_obs_max_abs": diff.max().item(),
                        "same_obs_mae": diff.mean().item(),
                        "same_obs_outside_tol": (diff > 0.005 + shadow.abs() * 0.005).sum().item(),
                        "independent_max_abs": (cpu - npu).abs().max().item(),
                    }
                )
                targets = [mocap_targets(model, d, a.numpy().astype(float)) for d, a in zip(envs, (cpu, npu))]
                for j in range(24):
                    t = chunk * 24 + j
                    substeps = round((t + 1) / (30 * model.opt.timestep)) - round(
                        t / (30 * model.opt.timestep)
                    )
                    row = {"step": t, "time_s": (t + 1) / 30}
                    for name, d, target in zip(("cpu", "npu"), envs, targets):
                        d.mocap_pos[:] = target[j, :, :3]
                        d.mocap_quat[:] = target[j, :, 3:7]
                        l, r = target[j, :, 7]
                        d.ctrl[:] = [l, -l, r, -r]
                        mj.mj_step(model, d, nstep=substeps)
                        mj.mj_forward(model, d)
                        assert np.isfinite(d.qpos).all() and not np.any(d.warning.number)
                        row[f"{name}_reward"] = reward(model, d)
                        for body, label in [
                            ("box", "cube"),
                            ("vx300s_left/gripper_link", "left"),
                            ("vx300s_right/gripper_link", "right"),
                        ]:
                            for axis, val in zip("xyz", d.body(body).xpos):
                                row[f"{name}_{label}_{axis}"] = val
                    steps.append(row)
                    if t % 3 == 2:
                        frame = Image.new("RGB", (448, 248))
                        for i, (name, d) in enumerate(zip(("CPU", "NPU"), envs)):
                            frame.paste(render(camera, d, "angle"), (224 * i, 24))
                            ImageDraw.Draw(frame).text(
                                (224 * i + 3, 4), f"{name}   {(t + 1) / 30:.1f}s   r={reward(model, d)}/4"
                            )
                        frames.append(frame)
                print(
                    f"chunk {chunk + 1}/25  same_obs_max={diff.max():.5f}  "
                    f"same_obs_outside={chunks[-1]['same_obs_outside_tol']}  "
                    f"reward={steps[-1]['cpu_reward']},{steps[-1]['npu_reward']}",
                    flush=True,
                )
        for filename, rows in [("chunks.csv", chunks), ("trajectory.csv", steps)]:
            with (out / filename).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        raw = np.asarray(history)
        np.savez_compressed(out / "actions.npz", cpu=raw[:, 0], npu=raw[:, 1], cpu_on_npu_images=raw[:, 2])
        summary = {
            "task": "ACT TransferCube (adapted wrist-camera/RDT2 controller)",
            "seed": seed,
            "instruction": prompt,
            "chunks": len(chunks),
            "steps": len(steps),
            "simulated_seconds": envs[0].time,
            "same_obs_max_abs": max(c["same_obs_max_abs"] for c in chunks),
            "same_obs_mae": float(abs(raw[:, 2] - raw[:, 1]).mean()),
            "same_obs_outside_tol": sum(c["same_obs_outside_tol"] for c in chunks),
            "compared_elements": int(raw[:, 1].size),
            "atol": 0.005,
            "rtol": 0.005,
        }
        for name in ("cpu", "npu"):
            rewards = [s[f"{name}_reward"] for s in steps]
            summary[name] = {"max_reward": max(rewards), "final_reward": rewards[-1], "success": 4 in rewards}
        for body in ("cube", "left", "right"):
            delta = [[s[f"cpu_{body}_{a}"] - s[f"npu_{body}_{a}"] for a in "xyz"] for s in steps]
            summary[f"max_{body}_separation_m"] = float(np.linalg.norm(delta, axis=-1).max())
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "448x248",
                "-r",
                "10",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out / "rollout.mp4"),
            ],
            input=b"".join(frame.tobytes() for frame in frames),
            check=True,
        )
        print(json.dumps(summary, indent=2))
    finally:
        ttnn.close_device(device)


if __name__ == "__main__":
    main()
