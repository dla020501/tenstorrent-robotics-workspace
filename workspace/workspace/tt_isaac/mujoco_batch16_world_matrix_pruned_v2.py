"""Tensor Hessian without duplicate FP32 gradient; precise gradient/search."""
from .mujoco_batch16_world_tensor_matrix import BatchWorld as PreviousWorld
from .mujoco_hessian_prune_v2 import install
class BatchWorld(PreviousWorld):
 def __init__(self,device,utils,initial,parameters):
  super().__init__(device,utils,initial,parameters)
  self.pruning=install(self.solver.compact.iteration.linear.program)
