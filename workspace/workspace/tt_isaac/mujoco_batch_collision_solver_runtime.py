"""Private pose -> original FK -> collision -> mixed contact solver on device.

Articulated state/forces are supplied inputs; no full dynamics claim.
"""
import numpy as np
from .storage import DATA
from .mujoco_batch_kinematics_runtime import DeviceBatchKinematics
from .mujoco_batch_collision_runtime_v2 import BatchCollision
from .mujoco_batch_fallback_runtime_v3 import MixedBatchSolver


class BatchCollisionSolver:
    def __init__(self,device,utils):
        import torch,ttnn
        self.tt,self.device,self.utils=ttnn,device,utils
        self.state=ttnn.from_torch(torch.zeros((4,224),dtype=torch.uint32),dtype=ttnn.uint32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
        root=DATA/'decplm/mujoco-adaptive'
        with np.load(root/'precision-kinematics-v1/metadata.npz') as a:self.kinematics=DeviceBatchKinematics(device,utils,a['real'],a['integer'],self.state)
        self.collision=BatchCollision(device,utils,4)
        with np.load(root/'preconstraint-gather-v1/metadata.npz') as a:self.solver=MixedBatchSolver(device,utils,{k:a[k].copy() for k in a.files})
        self.programs=self.solver.programs

    def geometry(self,state,values):
        self.tt.copy(state,self.state)
        fields=self.kinematics()
        contacts,self.flags,self.active=self.collision(fields[8],fields[9])
        self.values=[fields[0],*values[1:4],*contacts]
        return self.values

    def prepare(self,batches):
        # Warm every possible shape/cache signature before tracked captures.
        for state,values,core in batches:
            live=self.geometry(state,values)
            self.solver.compact.arguments(live);self.solver.compact.material.gather();self.solver.compact.material.expand(self.solver.compact.zero[0])
        state,values,core=batches[0]
        self.solver.prepare(self.geometry(state,values),core)
        self.solver.capture()

    def __call__(self,state,values,core,force_full=None):
        return self.solver.solve(self.geometry(state,values),core,force_full)
