"""Direct geometry body lookup in compact constraints, with validated mass fusion."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .mujoco_batch16_world_mass_fused_v2 import BatchWorld as Previous
from .mujoco_constraint_body_lookup_transform_v1 import install
class BatchWorld(Previous):
 def __init__(self,*args):
  super().__init__(*args)
  proof=read_json(DATA/'decplm/mujoco-adaptive/constraint-body-lookup-v2/native.json')
  assert proof['passed'] and closed(proof['sources_sha256'])
  self.body_lookup_transform=install(self.solver.compact.constraints)
