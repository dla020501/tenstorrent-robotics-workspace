"""Parallel original contact-array reset and packing; same physical equations."""
from .mujoco_batch_world_articulated_exact import BatchWorld as PreviousWorld
from .mujoco_batch_collision_parallel_v3 import BatchCollision

class BatchWorld(PreviousWorld):
    def __init__(self,device,utils,initial,parameters):
        super().__init__(device,utils,initial,parameters)
        self.collision=BatchCollision(device,utils,4)
