"""One bounded, cancellable NPU run with persisted numerical evidence."""
from dataclasses import asdict
import fcntl
import os
import sys
import time
import traceback

import numpy as np

from .physics import Config, reference_step
from .storage import DATA, now, read_json, write_json, device_lock_path


def execute(run_id):
    path = DATA / "runs" / run_id
    with (DATA / "launch.lock").open("a") as launch:
        fcntl.flock(launch, fcntl.LOCK_SH)
        state = read_json(path / "status.json")
    c = Config(**read_json(path / "config.json")).validate()
    device = None
    frames, all_z, all_v, all_zref, all_vref, sample_steps = [], [], [], [], [], []
    all_positions, all_velocities, reference_positions, reference_velocities = [], [], [], []

    def update(**changes):
        state.update(changes, updated_at=now())
        write_json(path / "status.json", state)

    try:
        with device_lock_path(c.device_id).open("w") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            from .device import create_device
            from .usd_scene import author_scene, read_initial_state, export_playback, read_joint_anchors
            update(state="starting", pid=os.getpid(), message="Authoring USD Physics scene")
            author_scene(path / "scene.usda", c)
            zref, vref = read_initial_state(path / "scene.usda", c)
            anchors = read_joint_anchors(path / "scene.usda", c)
            update(message="Opening real NPU; compiling device operations")
            opened = time.perf_counter()
            if state.get("driver") == "isaac_manager":
                from .isaac_backend import IsaacManagedPhysics
                device = IsaacManagedPhysics(c, path / "scene.usda")
            else:
                device = create_device(c, zref, vref, anchors)
            startup_seconds = time.perf_counter() - opened
            max_z_error = max_v_error = max_penetration = 0.0
            max_pair_penetration = max_joint_violation = 0.0
            diagnostics = {}
            finite = True

            def sample(step):
                nonlocal max_z_error, max_v_error, max_penetration, finite
                nonlocal max_pair_penetration, max_joint_violation, diagnostics
                z, v = device.snapshot()
                finite &= bool(np.isfinite(z).all() and np.isfinite(v).all())
                if not finite:
                    raise FloatingPointError("Non-finite NPU state")
                ze, ve = float(np.max(abs(z - zref))), float(np.max(abs(v - vref)))
                max_z_error, max_v_error = max(max_z_error, ze), max(max_v_error, ve)
                spatial = z.ndim >= 2
                height, vertical_v = (z[..., 2], v[..., 2]) if spatial else (z, v)
                ref_height, ref_v = (zref[..., 2], vref[..., 2]) if spatial else (zref, vref)
                max_penetration = max(max_penetration, float(np.maximum(c.floor - height, 0).max()))
                if c.scenario == "collision":
                    depth = np.maximum(np.min(2*c.half_extent-abs(z[:, 1]-z[:, 0]), axis=1), 0)
                    max_pair_penetration = max(max_pair_penetration, float(depth.max()))
                diagnostics = device.diagnostics() if hasattr(device, "diagnostics") else {}
                max_joint_violation = max(max_joint_violation, diagnostics.get("max_joint_limit_violation_m", 0))
                speed_squared = np.sum(v * v, axis=-1) if spatial else v**2
                energy = 0.5 * speed_squared + abs(c.gravity) * (height - c.floor)
                if c.scenario == "collision":
                    energy = energy * np.array([1, c.mass_ratio], np.float32)
                if c.scenario == "prismatic":
                    q = z[:, 0]-anchors[:, 0]
                    energy = c.joint_mass*0.5*speed_squared + 0.5*c.joint_stiffness*q*q
                frame = {"step": step, "time": step * c.dt,
                               "z": height[:64].reshape(-1).tolist(), "velocity": vertical_v[:64].reshape(-1).tolist(),
                               "reference_z": ref_height[:64].reshape(-1).tolist(),
                               "position_error": ze, "velocity_error": ve,
                               "mean_energy": float(energy.mean()),
                               "bodies_per_environment": c.bodies_per_environment,
                               **diagnostics}
                if spatial:
                    frame.update(position_xyz=z[:64].reshape(-1, 3).tolist(), velocity_xyz=v[:64].reshape(-1, 3).tolist(),
                                 reference_position_xyz=zref[:64].reshape(-1, 3).tolist(),
                                 reference_velocity_xyz=vref[:64].reshape(-1, 3).tolist(),
                                 mean_horizontal_speed=float(np.linalg.norm(v[..., :2], axis=-1).mean()))
                    all_positions.append(z); all_velocities.append(v)
                    reference_positions.append(zref.copy()); reference_velocities.append(vref.copy())
                frames.append(frame)
                sample_steps.append(step)
                all_z.append(height.copy()); all_v.append(vertical_v.copy())
                all_zref.append(ref_height.copy()); all_vref.append(ref_v.copy())
                write_json(path / "trajectory.json", {"frames": frames,
                           "displayed_environments": min(c.environments, 64),
                           "bodies_per_environment": c.bodies_per_environment,
                           "total_environments": c.environments})
                update(state="running", step=step, message="NPU integration + CPU comparison",
                       position_error=max_z_error, velocity_error=max_v_error,
                       max_penetration=max_penetration, device=device.metadata())

            start = time.perf_counter()
            sample(0)
            cpu_reference_seconds = 0.0
            step = 0
            while step < c.steps:
                if (path / "cancel").exists():
                    device.close()
                    device = None
                    update(state="cancelled", message="Stopped by user after current step")
                    return
                count = min(c.sample_every, c.steps-step)
                if hasattr(device, "step_many"):
                    device.step_many(count)
                else:
                    for _ in range(count):
                        device.step()
                cpu_start = time.perf_counter()
                for _ in range(count):
                    zref, vref = reference_step(zref, vref, c, anchors)
                cpu_reference_seconds += time.perf_counter() - cpu_start
                step += count
                sample(step)
            elapsed = time.perf_counter() - start
            if state.get("driver") == "isaac_manager":
                if not device.manager.publish_transforms_to_stage():
                    raise RuntimeError("Native manager could not publish transforms")
                device.stage.Export(str(path / "native-final.usda"))
            exported = export_playback(path / "trajectory.usda", c, frames)
            arrays = {"steps": sample_steps, "z": all_z, "velocity": all_v,
                      "reference_z": all_zref, "reference_velocity": all_vref}
            if all_positions:
                arrays.update(position_xyz=all_positions, velocity_xyz=all_velocities,
                              reference_position_xyz=reference_positions,
                              reference_velocity_xyz=reference_velocities)
            np.savez_compressed(path / "states.npz", **arrays)
            passed = (finite and max_z_error <= 1e-3 and max_v_error <= 1e-3 and max_penetration <= 1e-6
                      and max_pair_penetration <= 2e-4 and max_joint_violation <= 1e-6)
            report = {"passed": passed, "config": asdict(c), "device": device.metadata(),
                      "validation": {"finite": finite, "max_position_error_m": max_z_error,
                                     "max_velocity_error_m_s": max_v_error,
                                     "max_penetration_m": max_penetration,
                                     "max_pair_penetration_m": max_pair_penetration,
                                     "max_joint_limit_violation_m": max_joint_violation,
                                     "collision_events": diagnostics.get("collision_events", 0),
                                     "comparison_checkpoints": len(frames),
                                     "bodies_compared_per_checkpoint": c.environments*c.bodies_per_environment,
                                     "position_tolerance_m": 1e-3, "velocity_tolerance_m_s": 1e-3,
                                     "axes_compared": ["z"] if c.scenario == "drop" else ["x", "y", "z"]},
                      "timing": {"startup_seconds": startup_seconds,
                                 "verified_loop_seconds": elapsed,
                                 "environment_steps_per_second": c.environments * c.steps / elapsed,
                                 "cpu_reference_seconds": cpu_reference_seconds,
                                 "scope": "NPU + synchronization + CPU validation + progress IO; no speedup claim"},
                      "usd": exported, "driver": state.get("driver", "ttnn"), "completed_at": now(),
                      "limitations": ["fixed-orientation translation", "independent environments",
                                      "discrete plane and AABB pair contact; no contact friction between bodies",
                                      "one pair per environment or one anchored X prismatic joint",
                                      "no angular dynamics, stacking, arbitrary broadphase or revolute articulation",
                                      "no general tensor entity factories or arbitrary scenes",
                                      "Kit/RTX rendering is not tested"]}
            write_json(path / "report.json", report)
            device.close()
            device = None
            update(state="passed" if passed else "failed", report=report,
                   message="NPU rollout validated; USD playback exported" if passed else "Numerical tolerance failed")
    except BaseException as exc:
        traceback.print_exc()
        update(state="failed", message=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if device is not None:
            device.close()


if __name__ == "__main__":
    execute(sys.argv[1])
