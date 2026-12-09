"""Device-resident TT-NN state. Every physics operation executes on silicon."""
import importlib.metadata
import os
from collections import Counter

import numpy as np


def create_device(config, position, velocity, anchors=None):
    if config.execution_mode == "fused":
        if config.scenario != "prismatic" or anchors is None:
            raise ValueError("Fused execution requires prismatic state and authored anchors")
        from .fused import FusedPrismatic
        return FusedPrismatic(config, position, velocity, anchors)
    if config.scenario == "collision":
        from .coupled_device import PairedPhysics
        solver = PairedPhysics(config, position, velocity)
    elif config.scenario == "prismatic":
        from .coupled_device import PrismaticPhysics
        if anchors is None:
            raise ValueError("Prismatic solver requires authored USD anchors")
        solver = PrismaticPhysics(config, position, velocity, anchors)
    else:
        if config.execution_mode != "eager":
            raise ValueError("Optimized execution supports collision and prismatic only")
        return TenstorrentPhysics(config, position, velocity)
    if config.execution_mode == "eager":
        return solver
    from .optimized import OptimizedSolver
    return OptimizedSolver(solver)


class TenstorrentPhysics:
    def __init__(self, config, z, velocity):
        # Must be set BEFORE importing TT-NN; the worker is a fresh process.
        requested = str(config.device_id)
        if os.environ.get("TT_VISIBLE_DEVICES", requested) != requested:
            raise RuntimeError("TT_VISIBLE_DEVICES conflicts with selected device")
        os.environ["TT_VISIBLE_DEVICES"] = requested
        import torch
        import ttnn

        self.tt, self.torch, self.config = ttnn, torch, config
        self.counts = Counter()
        position = np.asarray(z, dtype=np.float32)
        velocity = np.asarray(velocity, dtype=np.float32)
        self.spatial = position.ndim == 2
        self.n = len(position)
        expected = (self.n, 3) if self.spatial else (self.n,)
        if position.shape != expected or velocity.shape != expected:
            raise ValueError("Expected matching (N,) or (N,3) state arrays")
        self.lateral = {}
        self.shape = (32, ((self.n + 1023) // 1024) * 32)
        self.mesh = ttnn.open_mesh_device(
            mesh_shape=ttnn.MeshShape(1, 1), physical_device_ids=[config.device_id],
        )
        self.z = self.velocity = None
        try:
            self.z = self._upload(position[:, 2] if self.spatial else position, config.floor)
            self.velocity = self._upload(velocity[:, 2] if self.spatial else velocity, 0)
            if self.spatial:
                for name, values in [("x", position[:, 0]), ("y", position[:, 1]),
                                     ("vx", velocity[:, 0]), ("vy", velocity[:, 1])]:
                    self.lateral[name] = self._upload(values, 0)
        except BaseException:
            self.close()
            raise

    def _upload(self, values, padding):
        host = np.full(self.shape, padding, dtype=np.float32)
        host.flat[:self.n] = values
        return self.tt.from_torch(self.torch.from_numpy(host), dtype=self.tt.float32,
                                  layout=self.tt.TILE_LAYOUT, device=self.mesh)

    def step(self):
        tt, c = self.tt, self.config
        temporary = []

        def op(name, *args):
            value = getattr(tt, name)(*args)
            temporary.append(value)
            self.counts[name] += 1
            return value

        old_z, old_v = self.z, self.velocity
        old_lateral = self.lateral
        try:
            vf = op("add", old_v, c.gravity * c.dt)
            zf = op("add", old_z, op("multiply", vf, c.dt))
            hit = op("logical_and", op("le", zf, c.floor), op("lt", vf, 0.0))
            bounce = op("multiply", vf, -c.restitution)
            slow = op("le", op("abs", vf), c.sleep_speed)
            bounce = op("where", slow, 0.0, bounce)
            new_z = op("maximum", zf, c.floor)
            new_v = op("where", hit, bounce, vf)
            lateral = {}
            if self.spatial:
                vx, vy = old_lateral["vx"], old_lateral["vy"]
                # Friction is bounded by the plane's normal impulse. At rest
                # Jn = |g|*dt, giving the expected mu*|g| sliding deceleration.
                if c.friction > 0:
                    normal = op("maximum", op("subtract", new_v, vf), 0.0)
                    speed = op("sqrt", op("add", op("multiply", vx, vx),
                                           op("multiply", vy, vy)))
                    remaining = op("maximum", op("subtract", speed,
                                         op("multiply", normal, c.friction)), 0.0)
                    inverse = op("reciprocal", op("maximum", speed, 1e-12))
                    factor = op("minimum", op("multiply", remaining, inverse), 1.0)
                    # Preserve free-flight velocity exactly when Jn = 0.
                    factor = op("where", op("gt", normal, 0.0), factor, 1.0)
                    lateral["vx"] = op("multiply", vx, factor)
                    lateral["vy"] = op("multiply", vy, factor)
                else:
                    # Multiplication creates owned output tensors consistently.
                    lateral["vx"] = op("multiply", vx, 1.0)
                    lateral["vy"] = op("multiply", vy, 1.0)
                lateral["x"] = op("add", old_lateral["x"], op("multiply", lateral["vx"], c.dt))
                lateral["y"] = op("add", old_lateral["y"], op("multiply", lateral["vy"], c.dt))
            self.z, self.velocity = new_z, new_v
            self.lateral = lateral
        finally:
            retained = (self.z, self.velocity, *self.lateral.values())
            for value in temporary:
                if not any(value is persistent for persistent in retained):
                    tt.deallocate(value)
            if self.z is not old_z:
                tt.deallocate(old_z)
                tt.deallocate(old_v)
                for value in old_lateral.values():
                    tt.deallocate(value)

    def snapshot(self):
        # Synchronous readback is for validation and display only.
        def read(tensor):
            return self.tt.to_torch(tensor).float().numpy().reshape(-1)[:self.n].copy()
        if self.spatial:
            return (np.column_stack([read(self.lateral["x"]), read(self.lateral["y"]), read(self.z)]),
                    np.column_stack([read(self.lateral["vx"]), read(self.lateral["vy"]), read(self.velocity)]))
        return read(self.z), read(self.velocity)

    def metadata(self):
        return {
            "execution": "real_tenstorrent_no_cpu_fallback", "dtype": "float32",
            "device_id": self.config.device_id,
            "visible_devices": os.environ["TT_VISIBLE_DEVICES"],
            "ttnn_version": importlib.metadata.version("ttnn"),
            "operations": dict(self.counts), "operation_calls": sum(self.counts.values()),
            "state_residency": "device between snapshots",
            "model": "xyz translation + Coulomb plane friction" if self.spatial else "vertical translation",
            "state_components": 6 if self.spatial else 2,
        }

    def close(self):
        if self.mesh is not None:
            for tensor in (self.z, self.velocity, *self.lateral.values()):
                if tensor is not None:
                    self.tt.deallocate(tensor)
            self.tt.close_mesh_device(self.mesh)
            self.mesh = self.z = self.velocity = None
            self.lateral.clear()
