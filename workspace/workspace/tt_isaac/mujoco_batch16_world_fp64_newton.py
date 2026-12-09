"""57-provider private-actuation world with FP64 compact Newton iteration."""
import numpy as np
from .storage import DATA
from .mujoco_batch16_world_control import BatchWorld as PreviousWorld
from .mujoco_batch16_fp64_solver import MixedBatchSolver

class BatchWorld(PreviousWorld):
 def __init__(self,device,utils,initial,parameters):
  super().__init__(device,utils,initial,parameters)
  with np.load(DATA/'decplm/mujoco-adaptive/preconstraint-gather-v1/metadata.npz') as z:self.solver=MixedBatchSolver(device,utils,{k:z[k].copy() for k in z.files})
  self.traced_programs=[*self.dynamics.programs.values(),*self.solver.programs]
