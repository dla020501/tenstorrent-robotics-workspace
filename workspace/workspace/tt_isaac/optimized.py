"""Fixed-address operation plans and device trace replay, with no host physics."""
from collections import Counter
import time


class OptimizedSolver:
    def __init__(self, solver):
        self.solver = solver
        self.plan, self.scratch, self.commits, self.traces = [], [], [], {}
        self.physics_steps = self.replay_calls = self.host_dispatches = self.commit_copies = 0
        self.plan_counts = Counter()
        self.closed = False
        started = time.perf_counter()
        try:
            self._prepare()
        except BaseException:
            self.close()
            raise
        self.prepare_seconds = time.perf_counter()-started

    def __getattr__(self, name):
        return getattr(self.solver, name)

    def _prepare(self):
        tt, mesh, state = self.tt, self.mesh, self.solver.state
        saved = {}
        try:
            for name, value in state.items():
                saved[name] = tt.clone(value)

            def record(name, *args):
                operation = getattr(tt, name)
                if not operation.is_cpp_operation:
                    raise RuntimeError(f"Expected a compiled TT-NN operation: {name}")
                result = operation(*args)
                if not tt.is_tensor_storage_on_device(result):
                    raise RuntimeError(f"Host output encountered: {name}")
                self.scratch.append(result)
                self.plan.append((name, args, result))
                self.plan_counts[name] += 1
                return result

            outputs = self.solver.compute(state, record)
            self.commits = [(value, state[name]) for name, value in outputs.items() if value is not state[name]]
            # Warm the exact preallocated-output variants before capturing.
            self._run_plan()
            tt.synchronize_device(mesh)
            if self.config.execution_mode == "trace":
                from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
                if not TRACE_ALLOC_TRACKING:
                    raise RuntimeError("Set TT_METAL_TRACE_ALLOC_TRACKING=1 before importing TT-NN for safe trace replay")
                for count in sorted({1, self.config.trace_batch}):
                    trace_id = tt.begin_trace_capture(mesh, cq_id=0)
                    try:
                        for _ in range(count):
                            self._run_plan()
                    finally:
                        tt.end_trace_capture(mesh, trace_id, cq_id=0)
                    self.traces[count] = trace_id
            # Capture/warmup must never change the caller's initial condition.
            for name, value in saved.items():
                tt.copy(value, state[name])
            tt.synchronize_device(mesh)
        finally:
            for value in saved.values():
                tt.deallocate(value)

    def _run_plan(self):
        for name, args, output in self.plan:
            getattr(self.tt, name)(*args, output_tensor=output)
        for source, destination in self.commits:
            self.tt.copy(source, destination)

    def step(self):
        self.step_many(1)

    def step_many(self, steps):
        if steps < 1:
            raise ValueError("Positive step count required")
        if self.config.execution_mode == "trace":
            batch = self.config.trace_batch
            blocks, remainder = divmod(steps, batch)
            for count, repeats in ((batch, blocks), (1, remainder)):
                for _ in range(repeats):
                    self.tt.execute_trace(self.mesh, self.traces[count], cq_id=0, blocking=False)
                    self.replay_calls += 1
        else:
            for _ in range(steps):
                self._run_plan()
            self.host_dispatches += steps*len(self.plan)
            self.commit_copies += steps*len(self.commits)
        self.physics_steps += steps
        self.solver.counts.update({name: count*steps for name, count in self.plan_counts.items()})

    def metadata(self):
        return {**self.solver.metadata(), "execution_mode": self.config.execution_mode,
                "operation_count_basis": "logical TT-NN operations expanded across user physics steps; excludes preparation",
                "physics_steps": self.physics_steps, "trace_replay_calls": self.replay_calls,
                "host_compute_dispatch_calls": self.host_dispatches,
                "state_commit_copy_calls": self.commit_copies,
                "prepare_seconds": self.prepare_seconds, "trace_batch": self.config.trace_batch,
                "trace_allocation_tracking": self.config.execution_mode == "trace",
                "persistent_scratch_tensors": len(self.scratch),
                "state_buffers": "fixed addresses, device-to-device commit"}

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.solver.mesh is not None:
            self.tt.synchronize_device(self.mesh)
            for trace in self.traces.values():
                self.tt.release_trace(self.mesh, trace)
            self.traces.clear()
            for tensor in self.scratch:
                self.tt.deallocate(tensor)
            self.scratch.clear()
            self.solver.close()
