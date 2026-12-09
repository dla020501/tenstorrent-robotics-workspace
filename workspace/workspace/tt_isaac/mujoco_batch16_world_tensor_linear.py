"""Experiment: tensor Hessian/gradient, raw FP64 solve, FP64 search and CRB."""
from .mujoco_batch16_world_cached_search import BatchWorld as PreviousWorld
from .mujoco_newton_tensor_linear_adapter import TensorLinear
from .mujoco_parallel_newton_direction_runtime import DeviceBatchNewtonDirection

class BatchWorld(PreviousWorld):
 def __init__(self,device,utils,initial,parameters):
  super().__init__(device,utils,initial,parameters)
  self.solver.compact.iteration.linear=TensorLinear(device,utils)
  self.solver.compact.iteration.direction=DeviceBatchNewtonDirection(device,utils,16)
