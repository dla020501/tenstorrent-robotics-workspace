"""Experimental direct root COM lookups in original compact constraints."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .mujoco_batch16_world_split_assembly_v2 import BatchWorld as PreviousWorld
from .mujoco_constraint_root_com_transform_v1 import install
class BatchWorld(PreviousWorld):
 def __init__(self,device,utils,initial,parameters):
  super().__init__(device,utils,initial,parameters)
  proof=read_json(DATA/'decplm/mujoco-adaptive/constraint-root-com-v1/native.json');assert proof['passed'] and closed(proof['sources_sha256'])
  self.root_com_transform=install(self.solver.compact.constraints)
