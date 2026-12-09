"""Render verified NPU geometry transforms, without running host physics."""
import os
os.environ.setdefault('MUJOCO_GL','egl')

import numpy as np

from .storage import DATA, now, read_json, write_json


def main():
    import mujoco
    from PIL import Image
    directory=DATA/'decplm'
    report=read_json(directory/'component-kinematics-metal.json',{})
    if not report.get('passed'):
        raise RuntimeError('A passed native-NPU kinematics report is required')
    m=mujoco.MjModel.from_binary_path(str(directory/'scene-mjx.mjb'))
    d=mujoco.MjData(m)
    camera=mujoco.MjvCamera()
    camera.lookat[:]=(0,0,.36);camera.distance=3.1;camera.azimuth=125;camera.elevation=-23
    option=mujoco.MjvOption()
    option.geomgroup[:]=1
    # The renderer consumes the device-computed transforms directly. No mj_step,
    # mj_forward, mj_kinematics or host IK is performed to produce this frame.
    with mujoco.Renderer(m,height=540,width=960) as renderer:
        for case in range(3):
            state=np.load(directory/f'component-kinematics-metal-case{case}.npz')
            d.xpos[:]=state['actual_0'];d.xquat[:]=state['actual_1']
            d.geom_xpos[:]=state['actual_2'];d.geom_xmat[:]=state['actual_3'].reshape(-1,9)
            renderer.update_scene(d,camera=camera,scene_option=option)
            Image.fromarray(renderer.render()).save(directory/f'kinematics-preview-{case}.png')
    write_json(directory/'preview.json',{'available':True,'checked_at':now(),
               'source':'Verified native TT-NN kinematics outputs, all 118 geometry transforms',
               'renderer':'MuJoCo offscreen rasterizer on host; no CPU dynamics',
               'frames':3,'task_success':False,'physics_rollout':False})


if __name__=='__main__':main()
