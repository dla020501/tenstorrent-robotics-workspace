"""Candidate split-precision matmul Hessian with FP64 gradient and search."""
from .mujoco_batch16_world_tensor_matrix import BatchWorld as PreviousWorld
from .mujoco_hessian_split_matmul import outer_dot
class BatchWorld(PreviousWorld):
 def __init__(self,device,utils,initial,parameters):
  super().__init__(device,utils,initial,parameters)
  self.solver.compact.iteration.linear.program.module.outer_dot=outer_dot
