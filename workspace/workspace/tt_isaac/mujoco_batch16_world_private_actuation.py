"""Use private FP64 hinge state for nominal unit-gear actuator forces."""
import numpy as np
from .storage import DATA,read_json
from .mujoco_g29_status import closed
from .mujoco_batch16_world_v2 import BatchWorld as PreviousWorld
from .mujoco_private_actuation_runtime import DevicePrivateActuation

class BatchWorld(PreviousWorld):
    def __init__(self,device,utils,initial,parameters):
        super().__init__(device,utils,initial,parameters)
        folder=DATA/'decplm/mujoco-adaptive/private-actuation-v1';proof=read_json(folder/'native-v2.json');assert proof['passed'] and proof['independent_original_c_verified'] and closed(proof['sources_sha256'])
        with np.load(folder/'metadata.npz') as z:meta={k:z[k].copy() for k in z.files}
        self.dynamics.actuation.function=DevicePrivateActuation(device,utils,self.integrator.state,**meta)
