"""Correct the simulation's camera ordering to the published RDT2 interface.

robots[0] is the right/action-first arm; robots[1] is the left/action-second arm.
utils.preprocess_data_from_umi reverses camera0,1 to left,right. The FM real
deployment likewise passes camera1 as left_stereo and camera0 as right_stereo.
The historical simulator instead concatenated0,1. Keep that source untouched.
"""
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from experiments.rdt2_sim.worker import LiftWorld


class PublishedCameraWorld(LiftWorld):
    def __init__(self):
        super().__init__()
        self.root=Path('/data/s2/minseok/rdt2-assets/evidence/paper_cpu_20261108/simulation')

    def observation(self):
        frames=[self.env.sim.render(384,384,camera_name=f'robot{i}_eye_in_hand')[::-1] for i in [1,0]]
        path=self.directory/f'observation_{self.query:03d}.jpg'
        Image.fromarray(np.concatenate(frames,axis=1)).save(path,quality=95)
        self.metrics['image_camera_order']=[1,0]
        self.metrics['action_arm_order']=[0,1]
        return {'image':str(path),'instruction':'Lift the pot with both hands.','steps':self.steps,
            'done':self.steps>=600 or self.metrics['stable_success'],'metrics':self.metrics}


def main():
    world=PublishedCameraWorld()
    for line in sys.stdin:
        request=json.loads(line)
        if request['command']=='reset':result=world.reset(request['seed'],request['label'])
        elif request['command']=='chunk':result=world.chunk(request['actions'])
        elif request['command']=='close':break
        else:raise ValueError(request['command'])
        print(json.dumps(result),flush=True)
    if world.video is not None:world.video.close()
    world.env.close()


if __name__=='__main__':main()
