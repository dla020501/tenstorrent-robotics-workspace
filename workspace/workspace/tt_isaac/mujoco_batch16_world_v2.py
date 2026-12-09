"""Complete batch16 world with the five additional distinct-trajectory providers."""
from .mujoco_batch16_world import BatchWorld as PreviousWorld
from .mujoco_batch_collision_runtime_v4 import BatchCollision

class BatchWorld(PreviousWorld):
    def __init__(self,device,utils,initial,parameters):
        super().__init__(device,utils,initial,parameters)
        self.collision=BatchCollision(device,utils,16)
