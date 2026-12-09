"""Project saved PhysX root and joint states into the Go1 camera model without stepping MuJoCo dynamics."""
from concurrent.futures import ProcessPoolExecutor
import argparse
from pathlib import Path
import sys
import imageio.v2 as imageio
import mujoco
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from mapush_sim import build_model


def render(path):
    d=np.load(path)
    root,dof,orig=d['root'],d['dof'],d['origin']
    out=ROOT/'media'/(path.stem+'.mp4')
    out.parent.mkdir(exist_ok=True)
    scene=build_model(root[0,5:7,:2]-orig[:2])
    data=mujoco.MjData(scene)
    ids=[scene.body(f'r{i}_trunk').id for i in range(2)]+[scene.body('box').id]
    qa=[scene.jnt_qposadr[scene.body_jntadr[i]] for i in ids]
    jids=[scene.joint(f'r{i}_{name}').id for i in range(2) for name in d['joint_names']]
    q=scene.jnt_qposadr[jids]
    camera=mujoco.MjvCamera()
    camera.lookat[:]=[5.1,.15*float(d['final'][1]),0.]
    camera.distance,camera.azimuth,camera.elevation=14.8,90.,-65.
    with mujoco.Renderer(scene,height=360,width=512) as ren,imageio.get_writer(out,fps=12,codec='libx264',quality=8,macro_block_size=1) as writer:
        for j,pose in enumerate(root):
            for k,b in enumerate(qa):
                data.qpos[b:b+3]=pose[k,:3]-orig
                data.qpos[b+3:b+7]=np.roll(pose[k,3:7],1)
            for k in range(2):
                g=scene.geom(f'obstacle{k}').id
                scene.geom_pos[g]=pose[5+k,:3]-orig
                scene.geom_quat[g]=np.roll(pose[5+k,3:7],1)
            data.qpos[q]=dof[j,:,0]
            data.mocap_pos[0]=[*d['final'][:2],.009]
            mujoco.mj_forward(scene,data)
            ren.update_scene(data,camera=camera)
            for pos,color in [(pose[3,:2]-orig[:2],[1.,.75,.08,.75]),(d['waypoint'][j],[.3,.8,1.,.8])]:
                geom=ren.scene.geoms[ren.scene.ngeom]
                mujoco.mjv_initGeom(geom,mujoco.mjtGeom.mjGEOM_CYLINDER,np.array([.14,.012,0.]),
                                    np.array([*pos,.025]),np.eye(3).flatten(),np.array(color,np.float32))
                ren.scene.ngeom+=1
            writer.append_data(ren.render())
    return str(out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('paths',type=Path,nargs='+')
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for path in pool.map(render,args.paths):print(path,flush=True)
