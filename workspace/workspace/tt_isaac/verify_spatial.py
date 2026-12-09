"""Real-hardware physical invariants for xyz translation and plane friction."""
import fcntl
import time

import numpy as np

from .device import TenstorrentPhysics
from .physics import Config, reference_step
from .storage import DATA, now, write_json, device_lock_path


def check_case(name, config, position, velocity, invariant):
    p, v = position.copy(), velocity.copy()
    backend = TenstorrentPhysics(config, p, v)
    positions, velocities = [p.copy()], [v.copy()]
    ep = ev = 0.0
    try:
        for _ in range(config.steps):
            backend.step()
            p, v = reference_step(p, v, config)
            actual_p, actual_v = backend.snapshot()
            assert np.isfinite(actual_p).all() and np.isfinite(actual_v).all()
            ep, ev = max(ep, float(abs(actual_p - p).max())), max(ev, float(abs(actual_v - v).max()))
            assert np.all(actual_p[:, 2] >= config.floor - 1e-6)
            positions.append(actual_p); velocities.append(actual_v)
        assert ep <= 1e-3 and ev <= 1e-3, (name, ep, ev)
        detail = invariant(np.array(positions), np.array(velocities))
        return {"name": name, "passed": True, "detail": detail,
                "max_position_error_m": ep, "max_velocity_error_m_s": ev,
                "environments": len(p), "steps": config.steps,
                "checked_every_step": True, "device": backend.metadata()}
    finally:
        backend.close()


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    report = {"state": "running", "passed": False, "cases": [], "updated_at": now()}

    def record(value):
        report["cases"].append(value)
        report["updated_at"] = now()
        write_json(DATA / "spatial-verification.json", report)
        print(value["name"], value["detail"], flush=True)

    with device_lock_path().open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = time.perf_counter()
        try:
            # Include zero and arbitrarily directed tangential velocities.
            c = Config(scenario="projectile", environments=37, steps=120, dt=1/240, ground_z=-100)
            p = np.zeros((37, 3), np.float32); p[:, 2] = 10
            v = np.zeros_like(p)
            v[:, 0] = np.linspace(-2, 2, 37); v[:, 1] = np.linspace(1, -1, 37)

            def ballistic(positions, velocities):
                t = c.steps * c.dt
                expected_xy = p[:, :2] + v[:, :2] * t
                assert np.max(abs(positions[-1, :, :2] - expected_xy)) < 2e-5
                assert np.array_equal(velocities[:, :, :2], np.broadcast_to(v[:, :2], velocities[:, :, :2].shape))
                return "공중 x/y 속도 보존·직선 이동 해석해 일치; 접촉 전 마찰 없음"

            record(check_case("3차원 탄도 / 공중 마찰 없음", c, p, v, ballistic))

            c = Config(scenario="slide", environments=37, steps=180, restitution=0, friction=0.3)
            p = np.zeros((37, 3), np.float32); p[:, 2] = c.floor
            angle = np.linspace(-np.pi, np.pi, 37, dtype=np.float32)
            v = np.column_stack((2*np.cos(angle), 2*np.sin(angle), np.zeros(37))).astype(np.float32)

            def sliding(positions, velocities):
                times = np.arange(c.steps + 1) * c.dt
                speeds = np.linalg.norm(velocities[:, :, :2], axis=2)
                exact = np.maximum(2 - c.friction * abs(c.gravity) * times, 0)
                assert np.max(abs(speeds - exact[:, None])) < 2e-4
                assert np.all(np.diff(speeds, axis=0) <= 2e-6)
                assert np.max(speeds[-1]) == 0
                direction = v[:, :2] / 2
                along = np.sum(positions[-1, :, :2] * direction, axis=1)
                exact_distance = 4 / (2 * c.friction * abs(c.gravity))
                assert np.max(abs(along - exact_distance)) <= 2*c.dt + 2e-4
                assert np.max(abs(positions[:, :, 2] - c.floor)) < 1e-7
                return "속도 max(v₀−μgt,0)·정지거리 해석해 일치; 운동에너지 단조 감소"

            record(check_case("Coulomb 마찰 / 정지거리", c, p, v, sliding))

            c = Config(scenario="slide", environments=1025, steps=120, friction=0)
            p = np.zeros((1025, 3), np.float32); p[:, 2] = c.floor
            v = np.zeros_like(p); v[:, 0] = 0.75; v[:, 1] = -0.5

            def frictionless(positions, velocities):
                assert np.array_equal(velocities[:, :, :2], np.broadcast_to(v[:, :2], velocities[:, :, :2].shape))
                assert np.max(abs(positions[-1, :, :2] - v[:, :2]*c.dt*c.steps)) < 3e-5
                return "1,025개 환경: 마찰 0에서 수평 운동량 보존·타일 패딩 통과"

            record(check_case("무마찰 수평 운동량 / 1,025개 환경", c, p, v, frictionless))

            c = Config(scenario="slide", environments=37, steps=12, friction=2)
            p = np.zeros((37, 3), np.float32); p[:, 2] = c.floor
            v = np.zeros_like(p); v[:, 0] = np.linspace(-0.1, 0.1, 37)

            def stopping(positions, velocities):
                assert np.all(velocities[1:, :, :2] == 0)
                assert np.all(positions[:, :, :2] == 0)
                return "마찰 충격량을 속도로 제한; 역방향 가속·영속도 NaN 없음"

            record(check_case("저속·영속도 / 마찰 방향 반전 방지", c, p, v, stopping))
            report.update(state="passed", passed=True, wall_seconds=time.perf_counter()-started)
        except BaseException as exc:
            report.update(state="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            report["updated_at"] = now()
            write_json(DATA / "spatial-verification.json", report)


if __name__ == "__main__":
    main()
