"""Real TT-NN solvers for paired contacts and anchored prismatic joints."""
import importlib.metadata
import os
from collections import Counter

import numpy as np


class ComponentSolver:
    """Own a fixed-size device tensor per component and release step scratch."""
    def __init__(self, config):
        requested = str(config.device_id)
        if os.environ.get("TT_VISIBLE_DEVICES", requested) != requested:
            raise RuntimeError("TT_VISIBLE_DEVICES conflicts with selected device")
        os.environ["TT_VISIBLE_DEVICES"] = requested
        if config.execution_mode == "trace":
            os.environ.setdefault("TT_METAL_TRACE_ALLOC_TRACKING", "1")
        import torch
        import ttnn
        self.tt, self.torch, self.config = ttnn, torch, config
        self.n = config.environments
        self.shape = (32, ((self.n+1023)//1024)*32)
        self.state, self.counts = {}, Counter()
        self.mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1),
                                         physical_device_ids=[config.device_id],
                                         trace_region_size=(config.trace_batch+1)*16*1024*1024
                                         if config.execution_mode == "trace" else 0)

    def upload(self, name, values):
        host = np.zeros(self.shape, dtype=np.float32)
        host.flat[:self.n] = np.asarray(values, np.float32)
        self.state[name] = self.tt.from_torch(self.torch.from_numpy(host), dtype=self.tt.float32,
                                            layout=self.tt.TILE_LAYOUT, device=self.mesh)

    def read(self, name):
        return self.tt.to_torch(self.state[name]).float().numpy().reshape(-1)[:self.n].copy()

    def step(self):
        old, temporary = self.state, []

        def op(name, *args):
            result = getattr(self.tt, name)(*args)
            temporary.append(result)
            self.counts[name] += 1
            return result

        try:
            self.state = self.compute(old, op)
        finally:
            retained = tuple(self.state.values())
            for tensor in temporary:
                if not any(tensor is value for value in retained):
                    self.tt.deallocate(tensor)
            if self.state is not old:
                for tensor in old.values():
                    if not any(tensor is value for value in retained):
                        self.tt.deallocate(tensor)

    def metadata(self):
        return {"execution": "real_tenstorrent_no_cpu_fallback", "dtype": "float32",
                "device_id": self.config.device_id, "visible_devices": os.environ["TT_VISIBLE_DEVICES"],
                "ttnn_version": importlib.metadata.version("ttnn"),
                "operations": dict(self.counts), "operation_calls": sum(self.counts.values()),
                "execution_mode": "eager", "host_compute_dispatch_calls": sum(self.counts.values()),
                "operation_count_basis": "logical TT-NN math operations; excludes initialization",
                "state_residency": "device between snapshots", "model": self.config.scenario,
                "state_components": len(self.state)}

    def close(self):
        if self.mesh is not None:
            for tensor in self.state.values():
                self.tt.deallocate(tensor)
            self.state.clear()
            self.tt.close_mesh_device(self.mesh)
            self.mesh = None


def plane_step(s, op, c):
    """Apply the validated plane-contact and Coulomb model to one body."""
    vf = op("add", s["vz"], c.gravity*c.dt)
    zf = op("add", s["z"], op("multiply", vf, c.dt))
    hit = op("logical_and", op("le", zf, c.floor), op("lt", vf, 0.0))
    rebound = op("where", op("le", op("abs", vf), c.sleep_speed), 0.0,
                 op("multiply", vf, -c.restitution))
    z = op("maximum", zf, c.floor)
    vz = op("where", hit, rebound, vf)
    vx, vy = s["vx"], s["vy"]
    if c.friction > 0:
        normal = op("maximum", op("subtract", vz, vf), 0.0)
        speed = op("sqrt", op("add", op("multiply", vx, vx), op("multiply", vy, vy)))
        remaining = op("maximum", op("subtract", speed, op("multiply", normal, c.friction)), 0.0)
        factor = op("minimum", op("multiply", remaining,
                        op("reciprocal", op("maximum", speed, 1e-12))), 1.0)
        factor = op("where", op("gt", normal, 0.0), factor, 1.0)
        vx, vy = op("multiply", vx, factor), op("multiply", vy, factor)
    return {"x": op("add", s["x"], op("multiply", vx, c.dt)),
            "y": op("add", s["y"], op("multiply", vy, c.dt)), "z": z,
            "vx": vx, "vy": vy, "vz": vz}


class PairedPhysics(ComponentSolver):
    def __init__(self, config, position, velocity):
        if position.shape != (config.environments, 2, 3) or velocity.shape != position.shape:
            raise ValueError("Pair state must have shape (environments, 2, 3)")
        super().__init__(config)
        try:
            for body, prefix in enumerate(("a", "b")):
                for axis, name in enumerate(("x", "y", "z")):
                    self.upload(prefix+name, position[:, body, axis])
                    self.upload(prefix+"v"+name, velocity[:, body, axis])
            self.upload("events", np.zeros(config.environments))
        except BaseException:
            self.close(); raise

    def compute(self, old, op):
        c = self.config
        a = plane_step({k[1:]: v for k, v in old.items() if k[0]=="a"}, op, c)
        b = plane_step({k[1:]: v for k, v in old.items() if k[0]=="b"}, op, c)
        delta = [op("subtract", b[axis], a[axis]) for axis in ("x", "y", "z")]
        pen = [op("add", op("multiply", op("abs", d), -1.0), 2*c.half_extent) for d in delta]
        contact = op("logical_and", op("ge", pen[0], 0.0),
                     op("logical_and", op("ge", pen[1], 0.0), op("ge", pen[2], 0.0)))
        use_x = op("logical_and", op("le", pen[0], pen[1]), op("le", pen[0], pen[2]))
        use_y = op("logical_and", op("lt", pen[1], pen[0]), op("le", pen[1], pen[2]))
        # Deterministic argmin tie-breaking: x, then y, then z.
        masks = [use_x, use_y, op("logical_not", op("logical_or", use_x, use_y))]
        normal = [op("where", mask, op("where", op("ge", d, 0.0), 1.0, -1.0), 0.0)
                  for mask, d in zip(masks, delta)]
        terms = [op("multiply", op("subtract", b["v"+axis], a["v"+axis]), n)
                 for axis, n in zip(("x", "y", "z"), normal)]
        closing = op("add", op("add", terms[0], terms[1]), terms[2])
        inv_b, inv_sum = 1/c.mass_ratio, 1+1/c.mass_ratio
        impact = op("logical_and", contact, op("lt", closing, 0.0))
        impulse = op("where", impact,
                     op("multiply", closing, -(1+c.restitution)/inv_sum), 0.0)
        depth = op("minimum", op("minimum", pen[0], pen[1]), pen[2])
        correction = op("where", contact, op("multiply", depth, 1/inv_sum), 0.0)
        for axis, n in zip(("x", "y", "z"), normal):
            change = op("multiply", impulse, n)
            separation = op("multiply", correction, n)
            a["v"+axis] = op("subtract", a["v"+axis], change)
            b["v"+axis] = op("add", b["v"+axis], op("multiply", change, inv_b))
            a[axis] = op("subtract", a[axis], separation)
            b[axis] = op("add", b[axis], op("multiply", separation, inv_b))
        return {**{"a"+k:v for k,v in a.items()}, **{"b"+k:v for k,v in b.items()},
                "events": op("add", old["events"], op("where", impact, 1.0, 0.0))}

    def diagnostics(self):
        return {"collision_events": int(self.read("events").sum())}

    def snapshot(self):
        position = np.stack([np.column_stack([self.read(prefix+axis) for axis in ("x", "y", "z")])
                             for prefix in ("a", "b")], axis=1)
        velocity = np.stack([np.column_stack([self.read(prefix+"v"+axis) for axis in ("x", "y", "z")])
                             for prefix in ("a", "b")], axis=1)
        return position, velocity


class PrismaticPhysics(ComponentSolver):
    def __init__(self, config, position, velocity, anchors):
        if position.shape != (config.environments, 3) or velocity.shape != position.shape or anchors.shape != position.shape:
            raise ValueError("Prismatic position, velocity and anchor must have shape (N,3)")
        super().__init__(config)
        try:
            for axis, name in enumerate(("ax", "ay", "az")):
                self.upload(name, anchors[:, axis])
            self.upload("q", position[:, 0]-anchors[:, 0])
            self.upload("w", velocity[:, 0])
            self.upload("x", position[:, 0])
        except BaseException:
            self.close(); raise

    def compute(self, s, op):
        c = self.config
        force = op("subtract", op("add", op("multiply", s["q"], -c.joint_stiffness), c.joint_force),
                     op("multiply", s["w"], c.joint_damping))
        w = op("add", s["w"], op("multiply", force, c.dt/c.joint_mass))
        q = op("add", s["q"], op("multiply", w, c.dt))
        upper = op("logical_and", op("ge", q, c.joint_limit), op("gt", w, 0.0))
        lower = op("logical_and", op("le", q, -c.joint_limit), op("lt", w, 0.0))
        w = op("where", op("logical_or", upper, lower), 0.0, w)
        q = op("minimum", op("maximum", q, -c.joint_limit), c.joint_limit)
        return {"ax": s["ax"], "ay": s["ay"], "az": s["az"], "q": q, "w": w,
                "x": op("add", s["ax"], q)}

    def snapshot(self):
        position = np.column_stack([self.read("x"), self.read("ay"), self.read("az")])
        velocity = np.zeros_like(position); velocity[:, 0] = self.read("w")
        return position, velocity

    def diagnostics(self):
        q = self.read("q")
        return {"joint_q": q[:64].tolist(),
                "max_joint_limit_violation_m": float(np.maximum(abs(q)-self.config.joint_limit, 0).max())}
