"""Reuse affine search and skip zero coefficients/curvature in FP64 assembly."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .mujoco_batch16_world_affine_search import BatchWorld as PreviousWorld
from .mujoco_newton_fp64_active_runtime import DeviceNewtonFP64Linear
class BatchWorld(PreviousWorld):
 def __init__(self,device,utils,initial,parameters):
  super().__init__(device,utils,initial,parameters)
  root=DATA/'decplm/mujoco-adaptive/newton-fp64-v1';proof=read_json(root/'native-active-v1.json')
  assert proof['passed'] and proof['bit_exact_previous_device'] and closed(proof['sources_sha256'])
  self.solver.compact.iteration.linear=DeviceNewtonFP64Linear(device,16,read_json(root/'reference.json')['impratio'])
