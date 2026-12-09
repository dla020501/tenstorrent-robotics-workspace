"""PhysX의 저장된 실제 qpos를 별도 프로세스에서 렌더링한다."""
import argparse
import json
from pathlib import Path
import os
os.environ.setdefault('MUJOCO_GL','egl')
import numpy as np
import mujoco
import imageio.v2 as imageio
from PIL import Image
from ..env import MuJoCoVectorEnv
from ..paths import OUTPUTS
from ..report import atomic_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=OUTPUTS/'reproduction/physx_reference/evaluation-task-nominal')
    directory=parser.parse_args().directory
    states=np.load(directory/'state.npz')['qpos'];env=MuJoCoVectorEnv(1,training=False,low_noise=False)
    writer=imageio.get_writer(directory/'evaluation.mp4',fps=10,codec='libx264',quality=7,macro_block_size=2)
    try:
        for index,qpos in enumerate(states):
            env.data[0].qpos[:]=qpos;mujoco.mj_forward(env.model,env.data[0])
            frame=env.render();writer.append_data(frame)
            if index in [0,len(states)//2,len(states)-1]:Image.fromarray(frame).save(directory/f'frame-{index:03d}.png')
    finally:writer.close();env.close()
    result=json.loads((directory/'result.json').read_text())
    result.update(online_render_error=result.get('render_error'),render_error=None,video='evaluation.mp4',
                  render_mode='offline_from_recorded_PhysX_states',video_frames=len(states),video_fps=10)
    atomic_json(directory/'result.json',result)
    print('기록된 PhysX 실제 상태 영상 생성:',len(states),'프레임')
if __name__=='__main__':main()
