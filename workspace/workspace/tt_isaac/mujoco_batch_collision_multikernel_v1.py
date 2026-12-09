"""Original contact equations co-scheduled across disjoint core ranges."""
from .mujoco_batch_collision_parallel_v5 import BatchCollision as Previous
from .mujoco_batch_collision_runtime_v2 import route
from .mujoco_collision_multikernel_runtime_v1 import Scheduler
class BatchCollision(Previous):
 def __init__(self,*args):
  super().__init__(*args);self.scheduler=Scheduler(self)
 def __call__(self,position,rotation):
  self.broadphase(position,rotation)
  if any(self.control(self.broadphase.status)):raise FloatingPointError('Invalid broadphase geometry')
  flags=self.utils.get_control_flags(self.tt.reshape(self.broadphase.groups,(self.b*185,)))
  active=route(flags,self.b,self.groups,self.providers)
  self.scheduler.run(active,(position,rotation));self.calls+=len(active)
  return self.assemble(active),flags,active
