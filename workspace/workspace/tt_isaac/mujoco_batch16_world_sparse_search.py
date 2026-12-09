"""Exact-zero sparse FP64 Hessian and search in the complete controlled world."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .mujoco_batch16_world_sparse_newton import BatchWorld as PreviousWorld
from .mujoco_newton_fp64_search_sparse_runtime import DeviceNewtonFP64Search
class BatchWorld(PreviousWorld):
 def __init__(self,device,utils,initial,parameters):
  super().__init__(device,utils,initial,parameters)
  root=DATA/'decplm/mujoco-adaptive';proof=read_json(root/'newton-fp64-search-v1/native-sparse-v1.json')
  assert proof['passed'] and proof['bit_exact_previous_device'] and closed(proof['sources_sha256'])
  metadata=read_json(root/'newton-fp64-iteration-v1/reference.json')['metadata']
  self.solver.compact.iteration.search=DeviceNewtonFP64Search(device,16,metadata)
