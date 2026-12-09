"""Reproduce native Isaac Sim PhysicsManager integration on real Tenstorrent."""
import fcntl

from .isaac_backend import IsaacManagedPhysics
from .physics import Config, reference_step
from .storage import DATA, now, write_json, device_lock_path
from .usd_scene import author_scene, read_initial_state, read_joint_anchors


def main(scenario="drop", execution_mode="eager", batch_size=1):
    DATA.mkdir(parents=True, exist_ok=True)
    c = Config(scenario=scenario, execution_mode=execution_mode, environments=37, steps=360)
    path = DATA / "native-scene.usda"
    with device_lock_path().open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        author_scene(path, c)
        z, v = read_initial_state(path, c)
        anchors = read_joint_anchors(path, c)
        backend = IsaacManagedPhysics(c, path)
        before, after = [], []
        from isaacsim.physics.manager import subscribe_physics_on_step_events
        pre = subscribe_physics_on_step_events(True, 0, lambda dt, context: before.append(dt))
        post = subscribe_physics_on_step_events(False, 0, lambda dt, context: after.append(dt))
        try:
            error_z = error_v = 0.0
            for start in range(0, c.steps, batch_size):
                count = min(batch_size, c.steps-start)
                backend.step_many(count)
                for _ in range(count):
                    z, v = reference_step(z, v, c, anchors)
                a, w = backend.snapshot()
                error_z = max(error_z, float(abs(a - z).max()))
                error_v = max(error_v, float(abs(w - v).max()))
            assert error_z <= 1e-3 and error_v <= 1e-3
            assert len(after) == c.steps and len(before) == c.steps
            assert backend.manager.get_simulated_physics_steps() == c.steps
            assert backend.manager.publish_transforms_to_stage()
            if a.ndim >= 2:
                a, w = a.reshape(-1, 3), w.reshape(-1, 3)
            for index in range(c.environments*c.bodies_per_environment):
                prim = backend.stage.GetPrimAtPath(f"/World/Body_{index:05d}")
                position = prim.GetAttribute("xformOp:translate").Get()
                velocity = prim.GetAttribute("physics:velocity").Get()
                if a.ndim == 2:
                    for axis in range(3):
                        assert abs(position[axis] - float(a[index, axis])) < 1e-7
                        assert abs(velocity[axis] - float(w[index, axis])) < 1e-7
                else:
                    assert abs(position[2] - float(a[index])) < 1e-7
            report = {"passed": True, "steps": c.steps, "environments": c.environments,
                      "scenario": scenario,
                      "manager_batch_size": batch_size, "checked_every_step": batch_size == 1,
                      "device": backend.metadata(), "position_error": error_z,
                      "velocity_error": error_v, "usd_transforms_published": True,
                      "event_callbacks": {"pre": len(before), "post": len(after)},
                      "checked_at": now()}
            backend.stage.Export(str(DATA / "native-result.usda"))
        finally:
            pre.unsubscribe()
            post.unsubscribe()
            backend.close()
        assert backend.manager.get_registered_physics_engines() == []
        assert not backend.manager.is_initialized()
        report["clean_teardown"] = True
        write_json(DATA / "native-integration.json", report)
        write_json(DATA / f"native-integration-{scenario}.json", report)
        suffix = "" if batch_size == 1 else f"-batch{batch_size}"
        write_json(DATA / f"native-integration-{scenario}-{execution_mode}{suffix}.json", report)
        print(report)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=["drop", "slide", "projectile", "collision", "prismatic"], default="drop")
    parser.add_argument("--execution-mode", choices=["eager", "reuse", "trace", "fused"], default="eager")
    parser.add_argument("--batch-size", type=int, choices=[1, 6], default=1)
    args = parser.parse_args()
    main(args.scenario, args.execution_mode, args.batch_size)
