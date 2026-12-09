"""Preserve the implicit solver's FP64 acceleration through private-state integration."""
from .mujoco_batch16_world_v2 import BatchWorld as PreviousWorld
from .mujoco_batch_raw_integrator import RawIntegration

class BatchWorld(PreviousWorld):
    def __init__(self,device,utils,initial,parameters):
        super().__init__(device,utils,initial,parameters)
        self.integrator=RawIntegration(self.integrator,self.implicit.function.raw)
