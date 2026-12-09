"""Candidate tensor matmul Hessian; FP64 gradient, direction, search and CRB."""
from .mujoco_batch16_world_tensor_matrix import BatchWorld as PreviousWorld
from .mujoco_hessian_matmul import outer_dot
class BatchWorld(PreviousWorld):
 def __init__(self,device,utils,initial,parameters):
  super().__init__(device,utils,initial,parameters)
  self.solver.compact.iteration.linear.program.module.outer_dot=outer_dot
