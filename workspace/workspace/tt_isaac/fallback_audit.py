"""Fail on Python host transfers/golden fallbacks while device steps execute."""
from collections import Counter
from contextlib import ExitStack
import fcntl
import os
from unittest.mock import patch

# Must be enabled before the first TT-NN import in this process.
os.environ.setdefault("TT_METAL_TRACE_ALLOC_TRACKING", "1")

import numpy as np

from .device import create_device
from .physics import Config, initial_spatial_state, joint_anchors, reference_step
from .storage import DATA, now, write_json, device_lock_path

MATH_OPS = ("add", "multiply", "subtract", "le", "lt", "ge", "gt", "abs", "where",
            "maximum", "minimum", "logical_and", "logical_or", "logical_not", "sqrt", "reciprocal")
HOST_APIS = ("to_torch", "from_torch", "from_device", "to_device", "as_tensor",
             "copy_device_to_host_tensor", "copy_host_to_device_tensor", "get_fallback_function")


class DeviceOnlyGuard:
    def __init__(self, tt):
        self.tt, self.stack = tt, ExitStack()
        self.calls = Counter(host_transfer_or_fallback=0, golden_function=0, device_outputs_checked=0)

    def __enter__(self):
        def forbidden(kind):
            def fail(*args, **kwargs):
                self.calls[kind] += 1
                raise RuntimeError(f"Forbidden during physical step: {kind}")
            return fail

        for name in HOST_APIS:
            if hasattr(self.tt, name):
                self.stack.enter_context(patch.object(self.tt, name, forbidden("host_transfer_or_fallback")))
        for name in MATH_OPS:
            original = getattr(self.tt, name)
            if not original.is_cpp_operation:
                raise AssertionError(f"Uncompiled physics operation: {name}")
            self.stack.enter_context(patch.object(original, "golden_function", forbidden("golden_function")))

            def checked(*args, _op=original, **kwargs):
                output = _op(*args, **kwargs)
                if not self.tt.is_tensor_storage_on_device(output):
                    raise AssertionError("Physical operation returned a host tensor")
                self.calls["device_outputs_checked"] += 1
                return output

            checked.is_cpp_operation = True
            self.stack.enter_context(patch.object(self.tt, name, checked))
        return self

    def __exit__(self, *exc):
        return self.stack.__exit__(*exc)


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    cases = []
    with device_lock_path().open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        for mode in ("eager", "reuse", "trace"):
            for scenario in ("collision", "prismatic"):
                c = Config(scenario=scenario, execution_mode=mode, environments=37, steps=360)
                p, v = initial_spatial_state(c)
                anchors = joint_anchors(c) if scenario == "prismatic" else None
                backend = create_device(c, p, v, anchors)
                try:
                    raw = getattr(backend, "solver", backend)
                    # Negative control: make sure the guard really rejects a readback.
                    with DeviceOnlyGuard(backend.tt) as negative:
                        try:
                            backend.tt.to_torch(next(iter(raw.state.values())))
                        except RuntimeError as exc:
                            assert "Forbidden" in str(exc)
                        else:
                            raise AssertionError("Host-transfer guard did not fire")
                    assert negative.calls["host_transfer_or_fallback"] == 1
                    with DeviceOnlyGuard(backend.tt) as guard:
                        if mode == "trace":
                            # Trace replay must advance without re-entering the
                            # Python equation builder or individual math operations.
                            with patch.object(raw, "compute", side_effect=AssertionError("Trace rebuilt equations")):
                                backend.step_many(c.steps)
                        elif mode == "reuse":
                            backend.step_many(c.steps)
                        else:
                            for _ in range(c.steps):
                                backend.step()
                        backend.tt.synchronize_device(backend.mesh)
                    actual_p, actual_v = backend.snapshot()
                    for _ in range(c.steps):
                        p, v = reference_step(p, v, c, anchors)
                    ep, ev = float(abs(actual_p-p).max()), float(abs(actual_v-v).max())
                    assert ep <= 1e-3 and ev <= 1e-3
                    assert guard.calls["host_transfer_or_fallback"] == guard.calls["golden_function"] == 0
                    if mode == "trace":
                        assert guard.calls["device_outputs_checked"] == 0
                    cases.append({"scenario":scenario, "execution_mode":mode, "passed":True,
                                  "guard_counters":dict(guard.calls), "negative_control_passed":True,
                                  "max_position_error_m":ep, "max_velocity_error_m_s":ev,
                                  "device":backend.metadata()})
                finally:
                    backend.close()
    report = {"passed":True, "checked_at":now(), "cases":cases,
              "scope":"Blocks Python TT-NN host-transfer and golden fallback entrypoints during stepping; checks math outputs have device storage. Trace also forbids Python equation-builder re-entry and uses TT-Metal allocation tracking. This is not a CPU-instruction or firmware-control audit."}
    write_json(DATA/"fallback-audit.json", report)
    print([(c["execution_mode"], c["scenario"], c["guard_counters"]) for c in cases])


if __name__ == "__main__":
    main()
