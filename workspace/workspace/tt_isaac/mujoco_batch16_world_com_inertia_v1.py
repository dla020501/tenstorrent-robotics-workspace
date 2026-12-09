"""Fused spatial inertia in the validated COM stage."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .mujoco_batch16_world_jacobian_v2 import BatchWorld as Previous
from .mujoco_com_inertia_transform_v1 import install
class BatchWorld(Previous):
 def __init__(self,*args):
  super().__init__(*args)
  for name in ('com-inertia-stage-v1','com-inertia-edges-v1'):
   proof=read_json(DATA/'decplm/mujoco-adaptive'/name/'native.json');assert proof['passed'] and closed(proof['sources_sha256'])
  self.com_inertia_transform=install(self.dynamics.programs['com_pos'])
