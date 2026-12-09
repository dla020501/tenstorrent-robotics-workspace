"""Cached shared search with traced invariant preparation each compact solve."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .mujoco_batch16_world_cached_shared_v1 import BatchWorld as Previous
from .mujoco_search_preparation_trace_runtime_v1 import Preparation
class BatchWorld(Previous):
 def __init__(self,*args):
  super().__init__(*args)
  proof=read_json(DATA/'decplm/mujoco-adaptive/cached-shared-preparation-trace-v2/native.json');assert proof['passed'] and closed(proof['sources_sha256'])
  search=self.solver.compact.iteration.search;self.search_preparation=Preparation(search);search.prepare_inputs=self.search_preparation
 def prepare(self,inputs):
  super().prepare(inputs)
  self.traced_programs.append(self.search_preparation);self.search_preparation.capture()
