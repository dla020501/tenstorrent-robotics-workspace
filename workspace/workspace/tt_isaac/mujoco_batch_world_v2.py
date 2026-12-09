"""Full nominal four-environment physics candidate; correctness before timing.

No intermediate CPU physics inputs. Graphs use persistent eager slots initially;
trace capture and throughput require subsequent validation.
"""
import numpy as np
from .storage import DATA
from .mujoco_batch_dynamics_runtime_v2 import BatchDynamics
from .mujoco_batch_integrator_runtime import DeviceBatchIntegrator
from .mujoco_batch_collision_runtime_v3 import BatchCollision
from .mujoco_batch_fallback_runtime_v3 import MixedBatchSolver
from .mujoco_batch_implicit_runtime import DeviceBatchImplicit


class BatchWorld:
    def __init__(self,device,utils,initial,parameters):
        root=DATA/'decplm/mujoco-adaptive'
        with np.load(root/'precision-integrator-v1/metadata.npz') as a:self.integrator=DeviceBatchIntegrator(device,utils,a['joints'],initial)
        self.dynamics=BatchDynamics(device,utils,self.integrator.state,parameters)
        self.collision=BatchCollision(device,utils,4)
        with np.load(root/'preconstraint-gather-v1/metadata.npz') as a:self.solver=MixedBatchSolver(device,utils,{k:a[k].copy() for k in a.files})
        with np.load(root/'precision-implicit-v1/metadata.npz') as a:self.implicit=DeviceBatchImplicit(device,utils,a['real'],4)

    def compute(self,inputs):
        self.fields=self.dynamics(*inputs)
        self.contacts,self.flags,self.active=self.collision(self.fields['geom_xpos'],self.fields['geom_xmat'])
        self.values=[*[self.fields[k] for k in ('qpos','qvel','subtree_com','cdof')],*self.contacts]
        self.core=[self.fields[k] for k in ('qacc_smooth','qM','qfrc_smooth','qacc_smooth')]

    def prepare(self,inputs):
        self.compute(inputs);self.solver.prepare(self.values,self.core)

    def __call__(self,inputs,force_full=None):
        self.compute(inputs);self.solved,self.mask,self.iterations=self.solver.solve(self.values,self.core,force_full)
        self.acceleration=self.implicit(self.fields['qM'],self.fields['actuator_moment'],self.fields['qfrc_smooth'],self.solved[2])
        return self.integrator(self.acceleration)
