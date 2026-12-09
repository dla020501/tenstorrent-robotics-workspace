"""Private FP64 actuation and 57 original collision providers for event-driven input."""
from .mujoco_batch16_world_private_actuation import BatchWorld as PreviousWorld
from .mujoco_batch_collision_runtime_v5 import BatchCollision

class BatchWorld(PreviousWorld):
    def __init__(self,device,utils,initial,parameters):
        super().__init__(device,utils,initial,parameters)
        self.collision=BatchCollision(device,utils,16)
