"""A narrow real PhysicsManager adapter for the Tenstorrent translational solver.

This registers lifecycle/stepping and transform publication. General rigid-body
tensor factories, arbitrary scenes and Kit/RTX application support are outside
this prototype's contract.
"""
import math
from pathlib import Path
import sys

from .storage import ROOT


def load_isaac_runtime():
    """Use a configured source build, leaving the upstream checkout unmodified."""
    import os
    stage = Path(os.environ.get("TT_ISAAC_LIBRARY_PATH", ROOT / "IsaacSim" /
                 "_cmake_build" / "isaacsim-libraries-release" / "python"))
    if stage.is_dir() and str(stage) not in sys.path:
        sys.path.insert(0, str(stage))
    from isaacsim.physics.manager import PhysicsManager
    from isaacsim.physics import registration
    return PhysicsManager, registration


class IsaacManagedPhysics:
    """Drive the NPU through the checked-out Isaac Sim C++ PhysicsManager."""
    def __init__(self, config, scene_path):
        from pxr import Usd, UsdUtils

        PhysicsManager, self.reg = load_isaac_runtime()
        self.config, self.path = config, Path(scene_path)
        self.stage = Usd.Stage.Open(str(scene_path))
        self.cache = UsdUtils.StageCache.Get()
        self.cache_id = self.cache.Insert(self.stage)
        self.stage_id = self.cache_id.ToLongInt()
        self.device = None
        self.steps = 0
        self.subscription_id = 0
        self.subscriptions = {}
        self.simulation_id = None
        self.manager = PhysicsManager.get_instance()
        if self.manager.is_initialized():
            self.cache.Erase(self.cache_id)
            raise RuntimeError("Use a fresh process: PhysicsManager already owns a simulation")
        self.simulation = self.reg.Simulation()
        s = self.simulation.simulation_fns
        s.initialize = self._initialize
        s.close = self._detach
        s.has_attached_stage = lambda: self.device is not None
        s.get_attached_stage = lambda: self.stage_id if self.device is not None else 0
        s.simulate = self._simulate
        s.simulate_async = self._simulate
        s.fetch_results = lambda: None
        s.check_results = lambda: self.device is not None
        s.publish_transforms_to_stage = self.publish
        s.get_simulation_step_count = lambda: self.steps
        s.get_simulation_timestamp = lambda: self.steps
        s.get_simulation_time_steps_per_second = lambda stage_id, scene: round(1 / config.dt)
        s.subscribe_physics_on_step_events = self._subscribe
        s.unsubscribe_physics_on_step_events = lambda key: self.subscriptions.pop(key, None)
        try:
            self.simulation_id = self.reg.register_simulation(self.simulation, "tenstorrent")
            if self.simulation_id == self.reg.k_invalid_simulation_id:
                raise RuntimeError("Isaac Sim rejected Tenstorrent registration")
            if not self.manager.switch_physics_engine("tenstorrent"):
                raise RuntimeError("Tenstorrent backend selection failed")
            self.manager.setup(dt=config.dt)
            # This backend borrows the prebound OpenUSD stage, identified by its
            # real StageCache ID. It does not interpret an OVStage native pointer.
            if not self.manager.initialize(0, self.stage_id):
                raise RuntimeError("Tenstorrent backend initialization failed")
        except BaseException:
            self.close()
            raise

    def _initialize(self, native_handle, identifier):
        if native_handle or int(identifier) != self.stage_id:
            raise ValueError("This prototype requires its own OpenUSD StageCache stage")
        from .device import create_device
        from .usd_scene import read_initial_state, read_joint_anchors
        z, v = read_initial_state(self.path, self.config)
        anchors = read_joint_anchors(self.path, self.config)
        self.device = create_device(self.config, z, v, anchors)
        return True

    def _subscribe(self, pre_step, order, callback):
        self.subscription_id += 1
        self.subscriptions[self.subscription_id] = (pre_step, order, callback)
        return self.subscription_id

    def _emit(self, pre_step, dt):
        context = self.reg.PhysicsStepContext()
        context.simulation_id = self.simulation_id
        for pre, order, callback in sorted(self.subscriptions.values(), key=lambda item: item[1]):
            if pre == pre_step:
                callback(dt, context)

    def _simulate(self, elapsed, current):
        if not math.isclose(elapsed, self.config.dt, rel_tol=1e-6):
            raise ValueError("Changing the timestep requires reinitialization")
        self._emit(True, elapsed)
        self.device.step()
        self.steps += 1
        self._emit(False, elapsed)

    def step(self):
        self.manager.step(steps=1)

    def step_many(self, steps):
        # Preserve pre/post callbacks and native bookkeeping for each step.
        self.manager.step(steps=steps)

    def snapshot(self):
        return self.device.snapshot()

    def diagnostics(self):
        return self.device.diagnostics() if hasattr(self.device, "diagnostics") else {}

    def metadata(self):
        return {**self.device.metadata(), "driver": "isaacsim.physics.manager.PhysicsManager",
                "registered_engine": "tenstorrent", "manager_steps": self.steps,
                "stage_id": self.stage_id, "tensor_entity_factories": "not implemented"}

    def publish(self):
        from pxr import Gf, UsdPhysics
        z, v = self.snapshot()
        if z.ndim >= 2:
            z, v = z.reshape(-1, 3), v.reshape(-1, 3)
        for index in range(self.config.environments * self.config.bodies_per_environment):
            prim = self.stage.GetPrimAtPath(f"/World/Body_{index:05d}")
            attr = prim.GetAttribute("xformOp:translate")
            position = attr.Get()
            if z.ndim == 2:
                attr.Set(Gf.Vec3d(*map(float, z[index])))
                velocity = Gf.Vec3f(*map(float, v[index]))
            else:
                attr.Set(Gf.Vec3d(position[0], position[1], float(z[index])))
                velocity = Gf.Vec3f(0, 0, float(v[index]))
            UsdPhysics.RigidBodyAPI(prim).GetVelocityAttr().Set(velocity)
        return True

    def _detach(self):
        if self.device is not None:
            self.device.close()
            self.device = None
        return True

    def close(self):
        if self.manager.is_initialized():
            self.manager.invalidate()
        self._detach()
        if self.simulation_id is not None:
            self.reg.unregister_simulation(self.simulation_id)
            self.simulation_id = None
        self.subscriptions.clear()
        self.cache.Erase(self.cache_id)
        self.simulation = None
