"""Validated collision-parallel world with exact parallel Newton factorization."""
import numpy as np
from .storage import DATA
from .mujoco_batch_world_collision_parallel import BatchWorld as PreviousWorld
from .mujoco_batch_newton_parallel_direction import MixedBatchSolver

class BatchWorld(PreviousWorld):
    def __init__(self,device,utils,initial,parameters):
        super().__init__(device,utils,initial,parameters)
        with np.load(DATA/'decplm/mujoco-adaptive/preconstraint-gather-v1/metadata.npz') as a:self.solver=MixedBatchSolver(device,utils,{k:a[k].copy() for k in a.files})
        self.traced_programs=[p for name,p in self.dynamics.programs.items() if name!='fwd_actuation']+self.solver.programs
