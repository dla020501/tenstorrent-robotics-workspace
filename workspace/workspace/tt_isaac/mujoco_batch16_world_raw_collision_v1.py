"""Ancestry world using only raw outputs from collision providers."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .mujoco_batch16_world_ancestry_v1 import BatchWorld as PreviousWorld
from .mujoco_collision_raw_runtime_v1 import install
class BatchWorld(PreviousWorld):
 def __init__(self,device,utils,initial,parameters):
  super().__init__(device,utils,initial,parameters)
  proof=read_json(DATA/'decplm/mujoco-adaptive/collision-raw-v1/native.json');assert proof['passed'] and closed(proof['sources_sha256'])
  self.raw_collision_providers=install(self.collision)
