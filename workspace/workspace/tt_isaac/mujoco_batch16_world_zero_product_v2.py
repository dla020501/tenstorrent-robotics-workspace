"""Zero-product assembly pruning with exact-order parallel FP64 finish."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .mujoco_batch16_world_dd_parallel_search_v2 import BatchWorld as PreviousWorld
from .mujoco_newton_fp64_zero_product_runtime_v2 import DeviceNewtonFP64Linear
class BatchWorld(PreviousWorld):
 def __init__(self,device,utils,initial,parameters):
  super().__init__(device,utils,initial,parameters)
  root=DATA/'decplm/mujoco-adaptive';proof=read_json(root/'newton-fp64-v1/native-zero-product-v2.json')
  assert proof['passed'] and proof['bit_exact_previous_device'] and closed(proof['sources_sha256'])
  metadata=read_json(root/'newton-fp64-iteration-v1/reference.json')['metadata']
  self.solver.compact.iteration.linear=DeviceNewtonFP64Linear(device,16,metadata[0])
