"""CPU-only demonstration teacher choosing the nearest180deg yaw branch."""
from experiments.rdt2_sim.worker import LiftWorld
from experiments.rdt2_sim.bridge import poses
from scipy.spatial.transform import Rotation
import numpy as np
import json
import sys


class ShortYawWorld(LiftWorld):
    def reset(self,seed,label):
        observation=super().reset(seed,label)
        yaw=Rotation.from_quat(self.obs['pot_quat']).as_euler('xyz')[2]
        nearest=(yaw+np.pi/2)%np.pi-np.pi/2
        rotation=Rotation.from_euler('z',nearest).as_matrix()
        self.expert_orientations=[rotation@p[:3,:3] for p in poses(self.env)]
        return observation


def main():
    world=ShortYawWorld()
    try:
        for line in sys.stdin:
            request=json.loads(line)
            if request['command']=='reset':result=world.reset(request['seed'],request['label'])
            elif request['command']=='expert':result=world.chunk(world.expert_chunk())
            elif request['command']=='close':break
            else:raise ValueError(request['command'])
            print(json.dumps(result),flush=True)
    finally:
        if world.video is not None:world.video.close()
        world.env.close()


if __name__=='__main__':main()
