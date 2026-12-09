"""Independent physical invariants and step-by-step checks on real hardware."""
import fcntl
import time

import numpy as np

from .device import TenstorrentPhysics
from .physics import Config, reference_step
from .storage import DATA, now, write_json, device_lock_path


def run_case(name, config, z0, v0, invariant):
    z, v = z0.copy(), v0.copy()
    device = TenstorrentPhysics(config, z, v)
    max_z = max_v = penetration = 0.0
    try:
        for step in range(config.steps):
            device.step()
            z, v = reference_step(z, v, config)
            actual_z, actual_v = device.snapshot()
            assert np.isfinite(actual_z).all() and np.isfinite(actual_v).all()
            max_z = max(max_z, float(abs(actual_z - z).max()))
            max_v = max(max_v, float(abs(actual_v - v).max()))
            penetration = max(penetration, float(np.maximum(config.floor - actual_z, 0).max()))
        assert max_z <= 1e-3 and max_v <= 1e-3 and penetration <= 1e-6
        detail = invariant(actual_z, actual_v)
        return {"name": name, "passed": True, "detail": detail,
                "max_position_error_m": max_z, "max_velocity_error_m_s": max_v,
                "max_penetration_m": penetration, "steps": config.steps,
                "environments": len(z0), "checked_every_step": True,
                "device": device.metadata()}
    finally:
        device.close()


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    cases = []
    report = {"state": "running", "passed": False, "cases": cases, "updated_at": now()}

    def record(case):
        cases.append(case)
        report["updated_at"] = now()
        write_json(DATA / "verification.json", report)
        print(case["name"], case["detail"], flush=True)

    with device_lock_path().open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = time.perf_counter()
        try:
            c = Config(environments=37, steps=120, dt=1 / 240, ground_z=-100)
            z0 = np.linspace(10, 11, 37, dtype=np.float32)
            v0 = np.full(37, 0.35, dtype=np.float32)

            def analytic(z, v):
                t = c.steps * c.dt
                exact_z = z0 + v0 * t + 0.5 * c.gravity * t**2
                exact_v = v0 + c.gravity * t
                z_error = float(abs(z - exact_z).max())
                euler_bound = abs(c.gravity) * t * c.dt / 2 + 3e-5
                assert z_error <= euler_bound
                assert float(abs(v - exact_v).max()) < 3e-5
                return f"37 bodies, analytic free fall within Euler bound ({z_error:.6g} m)"

            record(run_case("해석해 자유낙하 / 타일 패딩", c, z0, v0, analytic))

            c = Config(environments=37, steps=300, restitution=0)
            z0 = np.linspace(0.55, 3.5, 37, dtype=np.float32)
            v0 = np.linspace(-1, 1, 37, dtype=np.float32)

            def settled(z, v):
                assert np.all(z == np.float32(c.floor)) and np.all(v == 0)
                return "All 37 bodies settled at support height; zero velocity and penetration"

            record(run_case("완전 비탄성 충돌 / 정착", c, z0, v0, settled))

            c = Config(environments=1, steps=1, restitution=0.65)
            z0, v0 = np.array([0.501], dtype=np.float32), np.array([-2.0], dtype=np.float32)

            def restitution(z, v):
                expected = -(float(v0[0]) + c.gravity * c.dt) * c.restitution
                assert abs(float(v[0]) - expected) < 1e-6
                assert float(z[0]) == c.floor
                before = 0.5 * (float(v0[0]) + c.gravity * c.dt)**2
                after = 0.5 * float(v[0])**2
                assert abs(after / before - c.restitution**2) < 1e-6
                return "Impact velocity follows restitution; kinetic-energy ratio equals e²"

            record(run_case("반발계수 / 충돌 에너지", c, z0, v0, restitution))

            c = Config(environments=1025, steps=600, gravity=0)
            z0 = np.linspace(0.5, 4, 1025, dtype=np.float32)
            v0 = np.zeros(1025, dtype=np.float32)

            def stationary(z, v):
                assert np.array_equal(z, z0) and np.array_equal(v, v0)
                return "1,025 bodies × 600 steps: stationary state exactly preserved"

            record(run_case("장시간 상태 유지 / 1,025개 환경", c, z0, v0, stationary))
            report.update(state="passed", passed=True, wall_seconds=time.perf_counter() - start)
        except BaseException as exc:
            report.update(state="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            report["updated_at"] = now()
            write_json(DATA / "verification.json", report)


if __name__ == "__main__":
    main()
