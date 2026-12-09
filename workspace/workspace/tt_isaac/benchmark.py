"""Time solver loops separately from uploads, validation, USD and web IO."""
import fcntl
import platform
import time

import numpy as np

from .device import create_device
from .physics import Config, initial_spatial_state, joint_anchors, reference_step
from .storage import DATA, now, write_json, device_lock_path


def measure(scenario, environments=1024, steps=120, warmup=30):
    c = Config(scenario=scenario, environments=environments, steps=steps, friction=0)
    p, v = initial_spatial_state(c)
    anchors = joint_anchors(c) if scenario == "prismatic" else None
    backend = create_device(c, p, v, anchors)
    try:
        for _ in range(warmup):
            backend.step(); p, v = reference_step(p, v, c, anchors)
        backend.tt.synchronize_device(backend.mesh)
        started = time.perf_counter()
        for _ in range(steps):
            backend.step()
        backend.tt.synchronize_device(backend.mesh)
        device_seconds = time.perf_counter()-started
        started = time.perf_counter()
        for _ in range(steps):
            p, v = reference_step(p, v, c, anchors)
        cpu_seconds = time.perf_counter()-started
        actual_p, actual_v = backend.snapshot()
        ep, ev = float(abs(actual_p-p).max()), float(abs(actual_v-v).max())
        if ep > 1e-3 or ev > 1e-3:
            raise AssertionError((scenario, ep, ev))
        return {"scenario":scenario, "environments":environments, "steps":steps,
                "warmup_steps":warmup, "npu_loop_seconds":device_seconds,
                "cpu_reference_loop_seconds":cpu_seconds,
                "npu_environment_steps_per_second":environments*steps/device_seconds,
                "npu_time_over_cpu_reference":device_seconds/cpu_seconds,
                "reference_position_dtype":str(p.dtype), "device_dtype":"float32",
                "max_position_error_m":ep, "max_velocity_error_m_s":ev,
                "device":backend.metadata()}
    finally:
        backend.close()


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    with device_lock_path().open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        results = [measure(scenario) for scenario in ("collision", "prismatic")]
        report = {"checked_at":now(), "host":platform.machine(), "numpy":np.__version__,
                  "cases":results,
                  "scope":"Warm solver loops including Python dispatch and final NPU synchronization; excludes initial upload, compilation warmup, snapshots, numerical validation, USD and web IO.",
                  "limits":["CPU is the NumPy reference, not a GPU baseline",
                            "Joint reference computes in float64; NPU state is float32",
                            "Single wall-time sample; performance is sensitive to host load",
                            "High-level TT-NN dispatch/deallocation overhead is included"]}
        write_json(DATA/"benchmark.json", report)
        for result in results:
            print(result["scenario"], "NPU", result["npu_loop_seconds"],
                  "CPU reference", result["cpu_reference_loop_seconds"], flush=True)


if __name__ == "__main__":
    main()
