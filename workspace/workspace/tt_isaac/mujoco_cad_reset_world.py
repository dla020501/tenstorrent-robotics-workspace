"""Reset private pose before observation synchronization in the exact-C world."""
import numpy as np
from .mujoco_cad_world_v5 import MujocoCADWorld as VerifiedComponentsWorld


class MujocoCADResetWorld(VerifiedComponentsWorld):
    def reset(self,qpos,qvel,ctrl):
        initial=np.r_[np.asarray(qpos,dtype='float32').astype('float64'),
            np.asarray(qvel,dtype='float32').astype('float64'),0.]
        self.precision_advance.detector.reset(initial)
        return super().reset(qpos,qvel,ctrl)

    def runtime_metadata(self):
        result=super().runtime_metadata()
        result['private_reset_before_observation_sync']=True
        return result
