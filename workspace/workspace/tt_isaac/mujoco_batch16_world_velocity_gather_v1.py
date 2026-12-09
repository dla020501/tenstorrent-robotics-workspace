"""COM-gather world with proven static velocity selections."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .mujoco_batch16_world_com_gather_v1 import BatchWorld as Previous
from .mujoco_velocity_gather_transform_v1 import install
class BatchWorld(Previous):
 def __init__(self,*args):
  super().__init__(*args)
  for name in ('velocity-gather-stage-v1','velocity-static-gather-v1'):
   proof=read_json(DATA/'decplm/mujoco-adaptive'/name/'native.json');assert proof['passed'] and closed(proof['sources_sha256'])
  self.velocity_gather_transform=install(self.dynamics.programs['fwd_velocity'])
