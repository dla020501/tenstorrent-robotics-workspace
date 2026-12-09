"""Native two-FP32 batched candidate search, retaining audited FP64 finish."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .mujoco_batch16_world_cached_search import BatchWorld as PreviousWorld
from .mujoco_dd_parallel_search_runtime_v2 import DeviceDDSearch
class BatchWorld(PreviousWorld):
 def __init__(self,device,utils,initial,parameters):
  super().__init__(device,utils,initial,parameters)
  root=DATA/'decplm/mujoco-adaptive';proof=read_json(root/'dd-parallel-search-v2/native.json')
  assert proof['passed'] and proof['environments']==160 and proof['done_exact'] and proof['sticky_environments']>0 and closed(proof['sources_sha256'])
  metadata=read_json(root/'newton-fp64-iteration-v1/reference.json')['metadata'];self.solver.compact.iteration.search=DeviceDDSearch(device,16,metadata)
