"""Shared-dot world using proven direct tiled COM selections."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .mujoco_batch16_world_shared_dot_v1 import BatchWorld as Previous
from .mujoco_com_pos_gather_transform_v2 import install
class BatchWorld(Previous):
 def __init__(self,*args):
  super().__init__(*args);p=read_json(DATA/'decplm/mujoco-adaptive/com-pos-gather-stage-v2/native.json');assert p['passed'] and closed(p['sources_sha256'])
  self.com_gather_transform=install(self.dynamics.programs['com_pos'])
