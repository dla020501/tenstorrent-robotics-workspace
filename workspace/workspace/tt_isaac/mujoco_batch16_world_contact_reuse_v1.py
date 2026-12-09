"""Root COM constraints plus per-solve contact selection reuse."""
from .mujoco_batch16_world_root_com_v1 import BatchWorld as PreviousWorld
from .mujoco_contact_reuse_runtime_v1 import install

class BatchWorld(PreviousWorld):
    def __init__(self, device, utils, initial, parameters):
        super().__init__(device, utils, initial, parameters)
        self.contact_reuse = install(self.solver)
