"""Conservation laws and analytic joint responses on real Tenstorrent silicon."""
from dataclasses import replace
import fcntl
import time

import numpy as np

from .device import create_device
from .physics import Config, reference_step
from .storage import DATA, now, write_json, device_lock_path

EXECUTION_MODE = "eager"


def run_case(name, config, p0, v0, invariant, anchors=None):
    config = replace(config, execution_mode=EXECUTION_MODE)
    backend = create_device(config, p0, v0, anchors)
    p, v = p0.copy(), v0.copy()
    positions, velocities = [p.copy()], [v.copy()]
    ep = ev = 0.0
    try:
        for _ in range(config.steps):
            backend.step()
            p, v = reference_step(p, v, config, anchors)
            a, w = backend.snapshot()
            assert np.isfinite(a).all() and np.isfinite(w).all()
            ep = max(ep, float(abs(a-p).max())); ev = max(ev, float(abs(w-v).max()))
            positions.append(a); velocities.append(w)
        assert ep <= 1e-3 and ev <= 1e-3, (name, ep, ev)
        diagnostics = backend.diagnostics()
        detail = invariant(np.array(positions), np.array(velocities), diagnostics)
        return {"name": name, "passed": True, "detail": detail,
                "max_position_error_m": ep, "max_velocity_error_m_s": ev,
                "checked_every_step": True, "environments": config.environments,
                "steps": config.steps, "device": backend.metadata(), "diagnostics": diagnostics}
    finally:
        backend.close()


def main(execution_mode="eager"):
    global EXECUTION_MODE
    EXECUTION_MODE = execution_mode
    filename = "coupled-verification.json" if execution_mode == "eager" else f"coupled-verification-{execution_mode}.json"
    DATA.mkdir(parents=True, exist_ok=True)
    report = {"state": "running", "passed": False, "cases": [], "updated_at": now()}

    def record(value):
        report["cases"].append(value); report["updated_at"] = now()
        write_json(DATA/filename, report)
        print(value["name"], value["detail"], flush=True)

    with device_lock_path().open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        started = time.perf_counter()
        try:
            c = Config(scenario="collision", environments=37, steps=120, gravity=0,
                       friction=0, restitution=1)
            p = np.zeros((37, 2, 3), np.float32); p[:, :, 2] = 3
            p[:, 0, 0] = -1; p[:, 1, 0] = 1
            v = np.zeros_like(p); v[:, 0, 0] = 2; v[:, 1, 0] = -1

            def elastic(positions, velocities, diagnostics):
                momentum = velocities.sum(axis=2)
                energy = 0.5*(velocities**2).sum(axis=(2, 3))
                assert np.max(abs(momentum-momentum[0])) < 2e-5
                assert np.max(abs(energy-energy[0])) < 2e-5
                assert np.max(abs(velocities[-1, :, 0, 0]+1)) < 2e-5
                assert np.max(abs(velocities[-1, :, 1, 0]-2)) < 2e-5
                assert diagnostics["collision_events"] == 37
                assert np.min(abs(positions[:, :, 1, 0]-positions[:, :, 0, 0])) >= 1-2e-5
                return "37개 충돌: 운동량·운동에너지 보존, 동일 질량 속도 교환"

            record(run_case("탄성 충돌 / 보존 법칙", c, p, v, elastic))
            c = replace(c, mass_ratio=2, restitution=0.5)

            def unequal(positions, velocities, diagnostics):
                momentum = velocities[:, :, 0]+2*velocities[:, :, 1]
                assert np.max(abs(momentum-momentum[0])) < 3e-5
                # Independent closed-form 1D collision: uA=2,uB=-1,mA=1,mB=2.
                # General formula is expressed directly to avoid solver reuse.
                expected_a = (1*2+2*(-1)-2*.5*(2-(-1)))/3
                expected_b = (1*2+2*(-1)+1*.5*(2-(-1)))/3
                assert np.max(abs(velocities[-1, :, 0, 0]-expected_a)) < 3e-5
                assert np.max(abs(velocities[-1, :, 1, 0]-expected_b)) < 3e-5
                return "질량비 1:2·반발계수 0.5의 닫힌 해와 일치"

            record(run_case("질량비·반발계수 / 비탄성 충돌", c, p, v, unequal))
            c = replace(c, environments=1, steps=1, mass_ratio=1)
            p = np.zeros((1, 2, 3), np.float32); p[:, :, 2] = 3
            v = np.zeros_like(p)

            def coincident(positions, velocities, diagnostics):
                assert np.all(velocities == 0)
                assert abs(float(positions[-1, 0, 1, 0]-positions[-1, 0, 0, 0])-1) < 1e-6
                assert diagnostics["collision_events"] == 0
                return "일치하는 중심 분리·유한 상태·정지 물체에 충격량 없음"

            record(run_case("퇴화 접촉 / 중심 일치", c, p, v, coincident))
            # Exercise y and z normals, and an overlap whose velocities separate.
            c = replace(c, environments=3, steps=1, restitution=1, ground_z=-100)
            p = np.zeros((3, 2, 3), np.float32)
            p[0, 1, 1] = .99; p[1, 1, 2] = .99; p[2, 1, 0] = .99
            v = np.zeros_like(p); v[0, 0, 1] = 1; v[1, 0, 2] = 1
            v[2, 0, 0] = -1; v[2, 1, 0] = 1

            def normals(positions, velocities, diagnostics):
                assert abs(float(velocities[-1, 0, 1, 1])-1) < 1e-6
                assert abs(float(velocities[-1, 1, 1, 2])-1) < 1e-6
                assert np.array_equal(velocities[-1, 2], v[2])
                assert diagnostics["collision_events"] == 2
                return "y/z 법선 충격·분리 중 접촉에 추가 충격량 없음"

            record(run_case("접촉 법선·분리 방향", c, p, v, normals))
            _joint_cases(record)
            report.update(state="passed", passed=True, wall_seconds=time.perf_counter()-started)
        except BaseException as exc:
            report.update(state="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            report["updated_at"] = now()
            write_json(DATA/filename, report)


def _joint_cases(record):
    c = Config(scenario="prismatic", environments=37, steps=720, dt=1/240,
               joint_stiffness=8, joint_damping=0)
    anchor = np.zeros((37, 3), np.float32); anchor[:, 2] = 2
    p = anchor.copy(); p[:, 0] = .8
    v = np.zeros_like(p)

    def oscillator(positions, velocities, diagnostics):
        t = np.arange(c.steps+1)*c.dt
        omega = np.sqrt(c.joint_stiffness/c.joint_mass)
        exact = .8*np.cos(omega*t)
        assert np.max(abs(positions[:, :, 0]-exact[:, None])) < .8*omega*c.dt
        energy = .5*c.joint_mass*velocities[:, :, 0]**2 + .5*c.joint_stiffness*positions[:, :, 0]**2
        assert np.max(abs(energy/energy[0]-1)) < .015
        assert np.all(positions[:, :, 1] == 0) and np.all(positions[:, :, 2] == 2)
        return "스프링 진동 해석해·에너지 오차 한계·관절의 y/z 구속 통과"

    record(run_case("프리즈매틱 관절 / 진동 해석해", c, p, v, oscillator, anchor))
    c = replace(c, joint_damping=2*np.sqrt(8))

    def damped(positions, velocities, diagnostics):
        t = np.arange(c.steps+1)*c.dt
        omega = np.sqrt(c.joint_stiffness/c.joint_mass)
        exact = .8*(1+omega*t)*np.exp(-omega*t)
        assert np.max(abs(positions[:, :, 0]-exact[:, None])) < .006
        assert abs(positions[-1, :, 0]).max() < .003
        return "임계 감쇠 해석해와 일치·평형점으로 수렴"

    record(run_case("관절 감쇠 / 평형 수렴", c, p, v, damped, anchor))
    c = replace(c, steps=360, joint_stiffness=0, joint_damping=0,
                joint_force=50, joint_limit=.5, joint_displacement=0)
    p = anchor.copy()

    def limit(positions, velocities, diagnostics):
        assert np.max(abs(positions[:, :, 0])) <= .5
        assert np.all(positions[-1, :, 0] == .5) and np.all(velocities[-1] == 0)
        assert diagnostics["max_joint_limit_violation_m"] == 0
        return "외력 50 N에서도 이동 한계 0.5 m 유지·한계에서 정지"

    record(run_case("관절 이동 한계 / 외력", c, p, v, limit, anchor))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--execution-mode", choices=["eager", "reuse", "trace"], default="eager")
    main(parser.parse_args().execution_mode)
