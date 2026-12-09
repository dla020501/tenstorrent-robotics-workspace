"""DD broadcast world with co-scheduled original collision providers."""
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .mujoco_batch16_world_dd_broadcast_v1 import BatchWorld as Previous
from .mujoco_batch_collision_multikernel_v4 import BatchCollision
from .mujoco_collision_multikernel_runtime_v4 import Scheduler
class BatchWorld(Previous):
 def __init__(self,*args):
  super().__init__(*args)
  proof=read_json(DATA/'decplm/mujoco-adaptive/collision-multikernel-v6/native.json');assert proof['passed'] and closed(proof['sources_sha256'])
  self.collision.__class__=BatchCollision
  self.collision.scheduler=Scheduler(self.collision)
