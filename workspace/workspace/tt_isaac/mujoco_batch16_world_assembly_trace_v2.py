"""Raw collision world with device-gated static group assembly traces."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .mujoco_batch16_world_raw_collision_v1 import BatchWorld as PreviousWorld
from .mujoco_collision_assembly_trace_runtime_v1 import Assembly
class BatchWorld(PreviousWorld):
 def __init__(self,device,utils,initial,parameters):
  super().__init__(device,utils,initial,parameters)
  proof=read_json(DATA/'decplm/mujoco-adaptive/collision-assembly-trace-v3/native.json');assert proof['passed'] and closed(proof['sources_sha256'])
  from .mujoco_batch_collision_parallel_v5 import BatchCollision
  from .mujoco_collision_raw_runtime_v1 import install
  self.collision=BatchCollision(device,utils,16)
  install(self.collision)
  self.assembly=Assembly(self.collision)
 def prepare(self,inputs):
  super().prepare(inputs)
  self.traced_programs.extend(self.assembly.programs)
  self.assembly.capture()
