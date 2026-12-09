"""Experiment: FP32 tensor Hessian, FP64 gradient/direction/search and CRB."""
from .mujoco_batch16_world_cached_search import BatchWorld as PreviousWorld
from .mujoco_newton_tensor_matrix_adapter import TensorMatrixPreciseGradient
from .mujoco_mixed_newton_direction_runtime import DeviceMixedNewtonDirection
class BatchWorld(PreviousWorld):
 def __init__(self,device,utils,initial,parameters):
  super().__init__(device,utils,initial,parameters)
  self.solver.compact.iteration.linear=TensorMatrixPreciseGradient(device,utils)
  self.solver.compact.iteration.direction=DeviceMixedNewtonDirection(device,utils,16)
