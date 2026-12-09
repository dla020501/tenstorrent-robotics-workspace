"""Prepare invariant search layouts once per compact solve, with persistent buffers."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .mujoco_batch16_world_velocity_gather_v1 import BatchWorld as Previous
from .mujoco_dd_cached_shared_search_runtime_v2 import DeviceDDSearch
class BatchWorld(Previous):
 def __init__(self,*args):
  super().__init__(*args);root=DATA/'decplm/mujoco-adaptive'
  proof=read_json(root/'cached-shared-search-phase-v3/native.json');assert proof['passed'] and closed(proof['sources_sha256'])
  iteration=self.solver.compact.iteration;metadata=read_json(root/'newton-fp64-iteration-v1/reference.json')['metadata']
  iteration.search=DeviceDDSearch(iteration.device,16,metadata)
  old_setup=iteration.setup
  def setup(inputs,zero=None):
   old_setup(inputs,zero)
   first=not hasattr(iteration.search,'prepared_addresses')
   iteration.search.prepare_inputs(iteration.slots[:7],iteration.slots[7])
   if first:iteration.search.prepare_inputs(iteration.slots[:7],iteration.slots[7])
  iteration.setup=setup
