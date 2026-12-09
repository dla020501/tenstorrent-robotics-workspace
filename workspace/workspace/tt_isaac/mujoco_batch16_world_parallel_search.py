"""Reuse FP64 directional products during Newton search; C accuracy is separate."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .mujoco_batch16_world_active_linear import BatchWorld as PreviousWorld
from .mujoco_newton_fp64_parallel_search_runtime_v2 import DeviceNewtonFP64Search
class BatchWorld(PreviousWorld):
 def __init__(self,device,utils,initial,parameters):
  super().__init__(device,utils,initial,parameters)
  root=DATA/'decplm/mujoco-adaptive';proof=read_json(root/'newton-fp64-search-v1/native-parallel-v2.json')
  assert proof['passed'] and proof['all_outputs_bit_exact_affine_device'] and proof['done_exact_previous_device'] and proof['fp64_outputs_match_oracle'] and closed(proof['sources_sha256'])
  metadata=read_json(root/'newton-fp64-iteration-v1/reference.json')['metadata']
  self.solver.compact.iteration.search=DeviceNewtonFP64Search(device,16,metadata)
