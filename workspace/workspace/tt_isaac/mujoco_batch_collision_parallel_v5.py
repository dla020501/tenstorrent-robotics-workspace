"""Batched NoC writes for reset, group assembly and packed contact outputs."""
from .mujoco_batch_collision_parallel_v4 import BatchCollision as PreviousCollision
class BatchCollision(PreviousCollision):
 def launch(self,name,tensors,extra,size):
  if name=='mujoco_batch_collision_group_reader.cpp':name='mujoco_batch_collision_group_reader_v2.cpp'
  return super().launch(name,tensors,extra,size)
