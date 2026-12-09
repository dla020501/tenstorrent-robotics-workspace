"""Sixteen private states through complete device physics and mixed contact solving."""
import numpy as np
from .storage import DATA
from .mujoco_batch_world_trace import BatchWorld as TraceWorld
from .mujoco_batch_world_trace_v2 import StagedOutputs
from .mujoco_batch16_dynamics_runtime_v2 import BatchDynamics
from .mujoco_batch_integrator_runtime import DeviceBatchIntegrator
from .mujoco_batch_collision_parallel_v3 import BatchCollision
from .mujoco_batch16_fallback_runtime import MixedBatchSolver
from .mujoco_batch_implicit_runtime import DeviceBatchImplicit


class BatchWorld(TraceWorld):
    def __init__(self,device,utils,initial,parameters):
        if initial.shape!=(16,112):raise ValueError('Sixteen complete FP64 qpos/qvel/time states required')
        root=DATA/'decplm/mujoco-adaptive';self.device=device;self.initial=initial.copy()
        with np.load(root/'precision-integrator-v1/metadata.npz') as a:self.integrator=DeviceBatchIntegrator(device,utils,a['joints'],initial)
        self.dynamics=BatchDynamics(device,utils,self.integrator.state,parameters)
        self.collision=BatchCollision(device,utils,16)
        with np.load(root/'preconstraint-gather-v1/metadata.npz') as a:self.solver=MixedBatchSolver(device,utils,{k:a[k].copy() for k in a.files})
        with np.load(root/'precision-implicit-v1/metadata.npz') as a:self.implicit=DeviceBatchImplicit(device,utils,a['real'],16)
        d=self.dynamics
        d.read_velocity=StagedOutputs(d.read_velocity,[d.upload(np.zeros((16,54),np.float32))],d.tt,True)
        d.actuation=StagedOutputs(d.actuation,[d.upload(np.zeros((16,n),np.float32)) for n in (36,54)],d.tt)
        self.implicit=StagedOutputs(self.implicit,[d.upload(np.zeros((16,54),np.float32))],d.tt,True)
        self.traced_programs=[*d.programs.values(),*self.solver.programs]
