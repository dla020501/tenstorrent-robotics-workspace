"""Direct geometry ancestry and root COM in compact constraints."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .mujoco_batch16_world_contact_reuse_v1 import BatchWorld as PreviousWorld
from .mujoco_constraint_ancestry_transform_v1 import install
class BatchWorld(PreviousWorld):
 def __init__(self,device,utils,initial,parameters):
  super().__init__(device,utils,initial,parameters)
  proof=read_json(DATA/'decplm/mujoco-adaptive/constraint-ancestry-v2/native.json');assert proof['passed'] and closed(proof['sources_sha256'])
  self.ancestry_transform=install(self.solver.compact.constraints)
