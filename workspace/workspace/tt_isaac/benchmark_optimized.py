"""Matched eager/reuse/trace timings on real hardware, with separate validation."""
import fcntl
import os
import platform
import statistics
import time

os.environ.setdefault("TT_METAL_TRACE_ALLOC_TRACKING", "1")

import numpy as np

from .device import create_device
from .physics import Config, initial_spatial_state, joint_anchors, reference_step
from .storage import DATA, now, write_json, device_lock_path


def measure(scenario, environments, method, steps=240, trials=3, warmup=30):
    mode = "trace" if method.startswith("trace") else "fused" if method.startswith("fused") else method
    c = Config(scenario=scenario, execution_mode=mode, environments=environments,
               steps=steps, friction=0, trace_batch=6).validate()
    p, v = initial_spatial_state(c)
    anchors = joint_anchors(c) if scenario == "prismatic" else None
    opened = time.perf_counter()
    backend = create_device(c, p, v, anchors)
    startup_seconds = time.perf_counter()-opened

    def advance(count):
        if method in ("reuse", "trace_batch", "fused_batch"):
            backend.step_many(count)
        else:
            for _ in range(count):
                backend.step()

    try:
        a, w = backend.snapshot()
        assert np.array_equal(a, p) and np.array_equal(w, v), "Preparation advanced initial state"
        advance(warmup)
        backend.tt.synchronize_device(backend.mesh)
        for _ in range(warmup):
            p, v = reference_step(p, v, c, anchors)
        timings = []
        before = backend.metadata()
        for _ in range(trials):
            started = time.perf_counter()
            advance(steps)
            submitted = time.perf_counter()
            backend.tt.synchronize_device(backend.mesh)
            ended = time.perf_counter()
            cpu_started = time.perf_counter()
            for _ in range(steps):
                p, v = reference_step(p, v, c, anchors)
            cpu_seconds = time.perf_counter()-cpu_started
            actual_p, actual_v = backend.snapshot()
            ep, ev = float(abs(actual_p-p).max()), float(abs(actual_v-v).max())
            assert ep <= 1e-3 and ev <= 1e-3, (scenario, environments, method, ep, ev)
            timings.append({"npu_loop_seconds":ended-started,
                            "host_submission_seconds":submitted-started,
                            "tail_synchronize_seconds":ended-submitted,
                            "cpu_reference_seconds":cpu_seconds,
                            "max_position_error_m":ep, "max_velocity_error_m_s":ev})
        metadata = backend.metadata()
        median = statistics.median(t["npu_loop_seconds"] for t in timings)
        cpu = statistics.median(t["cpu_reference_seconds"] for t in timings)
        counters = {}
        for key in ("operation_calls", "host_compute_dispatch_calls", "trace_replay_calls"):
            if key in metadata:
                counters[key] = metadata[key]-before.get(key, 0)
        result = {"scenario":scenario, "environments":environments, "method":method,
                  "steps_per_trial":steps, "warmup_steps":warmup, "trials":timings,
                  "median_npu_seconds":median, "median_cpu_reference_seconds":cpu,
                  "npu_time_over_cpu_reference":median/cpu,
                  "environment_steps_per_second":environments*steps/median,
                  "startup_seconds":startup_seconds, "measured_counters":counters,
                  "reference_dtype":str(p.dtype), "device":metadata, "passed":True}
        print(scenario, environments, method, f"NPU={median:.6f}s CPU={cpu:.6f}s", flush=True)
        return result
    finally:
        backend.close()


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    report = {"state":"running", "passed":False, "cases":[], "checked_at":now(),
              "host":platform.machine(), "numpy":np.__version__,
              "scope":"Median of 3 warm 240-step loops, including host submission and final device synchronization. Upload, compilation, capture, snapshots, CPU validation, USD and web IO excluded. Same physics parameters and initial conditions across methods; state continues across trials.",
              "limits":["Submission and device execution overlap; this does not measure pure chip arithmetic time.",
                        "CPU baseline is NumPy, not a GPU; prismatic reference uses float64, NPU float32.",
                        "One chip and one host; timings depend on host load and workload size.",
                        "Isaac callbacks and dashboard sampling are excluded from these solver timings."]}
    with device_lock_path().open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            for scenario in ("collision", "prismatic"):
                for count in (1024, 8192):
                    group = []
                    for method in ("eager", "reuse", "trace_single", "trace_batch"):
                        value = measure(scenario, count, method)
                        group.append(value)
                        report["cases"].append(value)
                        value["speedup_over_eager"] = group[0]["median_npu_seconds"]/value["median_npu_seconds"]
                        write_json(DATA/"optimization-benchmark.json", report)
            report.update(state="passed", passed=True)
        except BaseException as exc:
            report.update(state="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            report["checked_at"] = now()
            write_json(DATA/"optimization-benchmark.json", report)


def measure_cpu(scenario, count, steps=240, warmup=30):
    c = Config(scenario=scenario, environments=count, steps=steps, friction=0)
    anchors = joint_anchors(c) if scenario == "prismatic" else None
    samples = []
    for _ in range(3):
        p, v = initial_spatial_state(c)
        for _ in range(warmup):
            p, v = reference_step(p, v, c, anchors)
        for _ in range(3):
            started = time.perf_counter()
            for _ in range(steps):
                p, v = reference_step(p, v, c, anchors)
            samples.append(time.perf_counter()-started)
    return {"scenario":scenario, "environments":count, "steps_per_trial":steps,
            "samples_seconds":samples, "median_seconds":statistics.median(samples),
            "reference_dtype":str(p.dtype)}


def cpu_control():
    """Measure reference loops without an open TT device or its host threads."""
    from .storage import read_json
    with device_lock_path().open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        report = read_json(DATA/"optimization-benchmark.json")
        controls = []
        for scenario in ("collision", "prismatic"):
            for count in (1024, 8192):
                control = measure_cpu(scenario, count)
                median = control["median_seconds"]
                controls.append(control)
                for case in report["cases"]:
                    if case["scenario"] == scenario and case["environments"] == count:
                        case["cpu_control_seconds"] = median
                        case["npu_time_over_cpu_control"] = case["median_npu_seconds"]/median
                print("CPU control", scenario, count, median, flush=True)
        report["cpu_control"] = {"checked_at":now(), "cases":controls,
                                 "scope":"9 warm 240-step NumPy trials per model/size, no open device; collected separately after NPU benchmarks. Paired CPU timings retained in original trials."}
        write_json(DATA/"optimization-benchmark.json", report)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-control", action="store_true")
    if parser.parse_args().cpu_control:
        cpu_control()
    else:
        main()
