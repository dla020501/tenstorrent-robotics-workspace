"""Direct geometry body lookup in compact constraints, with validated mass fusion."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .mujoco_batch16_world_weight_lookup_v1 import BatchWorld as Previous
from .mujoco_constraint_jacobian_transform_v2 import install
class BatchWorld(Previous):
 def __init__(self,*args):
  super().__init__(*args)
  proof=read_json(DATA/'decplm/mujoco-adaptive/constraint-jacobian-v2/native.json')
  assert proof['passed'] and closed(proof['sources_sha256'])
  edge=read_json(DATA/'decplm/mujoco-adaptive/constraint-jacobian-edges-v2/native.json');assert edge['passed'] and closed(edge['sources_sha256'])
  self.jacobian_transform=install(self.solver.compact.constraints)
