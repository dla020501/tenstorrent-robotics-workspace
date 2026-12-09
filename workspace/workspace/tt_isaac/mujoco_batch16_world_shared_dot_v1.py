"""Half-tile search with one shared parallel raw-direction conversion."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .mujoco_batch16_world_half_search_v1 import BatchWorld as Previous
from .mujoco_dd_shared_dot_search_runtime_v1 import DeviceDDSearch
from .mujoco_dd_gather_change_half_runtime_v2 import Probe
class BatchWorld(Previous):
 def __init__(self,*args):
  super().__init__(*args);root=DATA/'decplm/mujoco-adaptive';p=read_json(root/'shared-dot-search-v1/native.json');assert p['passed'] and closed(p['sources_sha256'])
  iteration=self.solver.compact.iteration;old=iteration.search;metadata=read_json(root/'newton-fp64-iteration-v1/reference.json')['metadata']
  search=DeviceDDSearch(old.device,16,metadata);search.gather=Probe(old.device,search.gather_inputs,metadata[0]);iteration.search=search
