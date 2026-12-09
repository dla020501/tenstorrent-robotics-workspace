"""Ancestry/raw collision world with allocation-tracked narrowphase traces."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .mujoco_batch16_world_raw_collision_v1 import BatchWorld as PreviousWorld
from .mujoco_collision_trace_runtime_v1 import TracedCollision
class BatchWorld(PreviousWorld):
 def __init__(self,device,utils,initial,parameters):
  super().__init__(device,utils,initial,parameters)
  proof=read_json(DATA/'decplm/mujoco-adaptive/collision-trace-v1/native.json');assert proof['passed'] and closed(proof['sources_sha256'])
  self.collision=TracedCollision(self.collision)
 def prepare(self,inputs):
  super().prepare(inputs)
  self.traced_programs.extend(self.collision.programs)
  self.collision.capture()
