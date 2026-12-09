"""Fixed collision schedule with two-core half-tile contact candidate evaluation."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .mujoco_batch16_world_multikernel_v2 import BatchWorld as Previous
from .mujoco_dd_gather_change_half_runtime_v2 import Probe
class BatchWorld(Previous):
 def __init__(self,*args):
  super().__init__(*args);root=DATA/'decplm/mujoco-adaptive'
  for name in ('dd-search-half-v3','dd-gather-half-boundaries-v2'):
   proof=read_json(root/name/'native.json');assert proof['passed'] and closed(proof['sources_sha256'])
  search=self.solver.compact.iteration.search;impratio=read_json(root/'newton-fp64-search-v1/reference.json')['metadata'][0]
  search.gather=Probe(search.device,search.gather_inputs,impratio)
