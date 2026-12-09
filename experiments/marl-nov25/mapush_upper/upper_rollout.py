"""Checkpoint-level long-horizon transfer on the shared two-Go1 MuJoCo scene."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import imageio.v2 as imageio
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from mapush_policy import UPSTREAM
from mapush_sim import MapushEnv, quat
from upper_checkpoint import load_checkpoint

sys.path.insert(0, str(UPSTREAM/'mqe/envs/wrappers/utils'))
from trajectory import TrajectoryPlanner

ROOT = Path(__file__).resolve().parent
UPPER = UPSTREAM/'resources/goals_net/example.pt'
MID = UPSTREAM/'resources/command_nets/1.2x1.2.pt'


@torch.no_grad()
def act(model, x):
    return model.act(x, torch.zeros(len(x),1,64), torch.ones(len(x),1), deterministic=True)[0]


class UpperTask:
    max_steps = 8000

    def __init__(self, seed, mid):
        self.mid = mid
        rng = np.random.default_rng(seed)
        self.obstacles = rng.uniform([3,-7.5], [14,7.5], (2,2))
        self.env = env = MapushEnv(obstacles=self.obstacles)
        env.reset(seed)
        for i, qa in enumerate(env.root_q[:2]):
            env.data.qpos[qa:qa+3] = [.5+rng.uniform(-.05,.05), (.45 if i==0 else -.45)+rng.uniform(-.03,.03), .4]
            env.data.qpos[qa+3:qa+7] = [1,0,0,0]
        qa = env.root_q[2]
        env.data.qpos[qa:qa+3] = [1.6,0,.55]
        env.data.qpos[qa+3:qa+7] = quat([0,0,np.pi/4])
        env.friction = float(rng.uniform(.6,.7))
        env.model.geom_friction[:,0] = env.friction
        for i in range(2):
            env.model.geom_quat[env.model.geom(f'obstacle{i}').id] = quat(
                rng.uniform([-.01,-.01,-.01], [.01,.01,2*np.pi]))
        mujoco.mj_forward(env.model, env.data)
        self.final = rng.normal(size=3).astype(np.float32)
        self.final[0] = 9.5+abs(self.final[0])
        self.final[1] += 3*np.sign(self.final[1])
        self.final[2] = .1
        env.goal = np.array([8.,0.])
        self.target_z = .1
        np.random.seed(seed)
        p = torch.tensor(env.data.xpos[env.box_id:env.box_id+1],dtype=torch.float32)
        self.planner = TrajectoryPlanner(1,p,torch.from_numpy(self.final[None]),device='cpu')
        self.route = self.planner.get_trajectory()
        self.update_waypoint()

    def update_waypoint(self):
        p = self.env.data.xpos[self.env.box_id:self.env.box_id+1]
        self.waypoint = self.planner.update_next_planning_position(
            torch.tensor(p,dtype=torch.float32), self.route)[0].numpy().copy()

    def observation(self):
        e = self.env
        rpy = Rotation.from_matrix(e.data.xmat[e.robot_ids].reshape(-1,3,3)).as_euler('xyz')%(2*np.pi)
        obs = np.concatenate([e.data.xpos[e.robot_ids].flatten(),rpy.flatten(),e.goal,
                              e.data.xpos[e.box_id,:2],np.roll(e.data.xquat[e.box_id],-1),
                              self.obstacles.flatten(), self.waypoint])
        return torch.from_numpy(obs.astype(np.float32))[None]

    def distance(self):
        return float(np.linalg.norm(self.env.data.xpos[self.env.box_id,:2]-self.final[:2]))

    def step(self, action):
        e = self.env
        # OpenRL adapter halves both continuous upper action channels; original wrapper maps to metres.
        sub = np.clip(.5 * action.reshape(2), -1, 1)*[7,5.5]+[7,0]
        cmd = act(self.mid,torch.from_numpy(e.observe())).numpy()
        e.step(cmd, outer_scale=.5)
        if np.linalg.norm(np.r_[e.goal-sub,self.target_z-.15]) > .2:
            e.goal = sub.copy()
            self.target_z = .15
        self.update_waypoint()
        dist = self.distance()
        success = dist<1.
        rew = .3/(1+dist)+.5/(1+np.linalg.norm(sub-self.waypoint))
        rew -= np.sum(.1/(1+np.linalg.norm(self.obstacles-sub,axis=1)))
        rew += 2.*success
        return float(rew), bool(success)

    def update_render_state(self):
        # Refresh mocap and derived coordinates on the same schedule in every evaluation arm.
        self.env.data.mocap_pos[0] = [*self.final[:2],.009]
        mujoco.mj_forward(self.env.model,self.env.data)

    def render(self):
        e = self.env
        # Show the final success circle (green) and keep the same camera through the episode.
        if e.renderer is None:
            e.renderer=mujoco.Renderer(e.model,height=360,width=512)
        self.update_render_state()
        cam=mujoco.MjvCamera()
        cam.lookat[:] = [5.,.15*self.final[1],0.]
        cam.distance,cam.azimuth,cam.elevation=14.8,90.,-65.
        e.renderer.update_scene(e.data, camera=cam)
        scene=e.renderer.scene
        for pos,color in [(e.goal,[1.,.75,.08,.75]),(self.waypoint,[.3,.8,1.,.8])]:
            geom=scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom,mujoco.mjtGeom.mjGEOM_CYLINDER,np.array([.14,.012,0.]),
                                np.array([*pos,.025]),np.eye(3).flatten(),np.array(color,np.float32))
            scene.ngeom+=1
        return e.renderer.render().copy()


@torch.no_grad()
def episode(seed, upper, mid, predict, *, mode='eval', steps=8000, video=None):
    start=time.monotonic()
    task=UpperTask(seed,mid)
    env=task.env
    std=upper.models['policy'].act.action_out.logstd._bias.reshape(-1).exp()
    gen=torch.Generator().manual_seed(5000+seed)
    if video: writer=imageio.get_writer(video,fps=12,codec='libx264',quality=8,macro_block_size=1)
    obs_log,actions,rewards,records=[],[],[],[]
    initial_hash=hashlib.sha256(b''.join(np.asarray(x,dtype='<f8').tobytes() for x in
                             [env.data.qpos,env.data.qvel,task.final,task.obstacles,env.model.geom_quat,env.friction,task.route])).hexdigest()
    near=task.distance()
    start_distance=near
    try:
        for t in range(steps):
            obs=task.observation()
            mean=predict(obs)
            action=mean+std*torch.randn(mean.shape,generator=gen) if mode=='collect' else mean
            if t%32==0:
                if video:
                    writer.append_data(task.render())
                elif mode=='eval':
                    task.update_render_state()
            r, success=task.step(action.numpy())
            if mode=='collect' or t%25==0:
                obs_log.append(obs[0].numpy().copy())
                actions.append(action[0].numpy().copy())
                rewards.append(r)
            near=min(task.distance(),near)
            if t%100==0 or success or t+1==steps:
                records.append(dict(t=t+1,box_xy=env.data.xpos[env.box_id,:2].tolist(),dist=task.distance(),
                                    robot_heights=env.data.xpos[env.robot_ids,2].tolist()))
            if success: break
        if video: writer.append_data(task.render())
        summary=dict(seed=seed,start_sha256=initial_hash,steps=t+1,goal_xy=task.final[:2].tolist(),
                     obstacle_xy=task.obstacles.tolist(),start_m=start_distance,closest_m=near,final_m=task.distance(),
                     success=success,end_reason='goal' if success else 'time_limit' if steps==task.max_steps else 'collection_horizon',
                     wall_s=time.monotonic()-start,trace=records)
        batch=dict(obs=np.asarray(obs_log),action=np.asarray(actions),reward=np.asarray(rewards,dtype=np.float32),
                   next_obs=task.observation().numpy(),done=np.array(success))
        return summary,batch
    finally:
        if video: writer.close()
        env.close()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('backend',choices=['cpu','tt'])
    ap.add_argument('mode',choices=['eval','collect'])
    ap.add_argument('--updated',type=Path)
    ap.add_argument('--seeds',type=int,nargs='+',required=True)
    ap.add_argument('--steps',type=int,default=8000)
    ap.add_argument('--video-seed',type=int,default=-1)
    args=ap.parse_args()
    torch.set_num_threads(1)
    upper,mid=load_checkpoint(UPPER),load_checkpoint(MID)
    if args.updated:
        upper.models['policy'].load_state_dict(torch.load(args.updated,map_location='cpu',weights_only=True)['policy'])
    device=None
    if args.backend=='tt':
        import ttnn
        from upper_tt import ActorTT
        device=ttnn.open_device(device_id=0)
        predict=ActorTT(upper.models['policy'],device).forward
    else:
        predict=lambda obs:act(upper,obs)
    weights_label='released' if args.updated is None else 'updated' if args.updated.stem==f'updated_{args.backend}' else f'on_{args.updated.stem}'
    label=f'{args.mode}_{args.backend}_{weights_label}'
    try:
        for seed in args.seeds:
            key=f'{label}_{seed}'
            row,batch=episode(seed,upper,mid,predict,mode=args.mode,steps=args.steps,
                              video=ROOT/'media'/f'{key}.mp4' if args.video_seed in (-2,seed) else None)
            np.savez_compressed(ROOT/f'{key}.npz',**batch)
            (ROOT/f'{key}.json').write_text(json.dumps(row,indent=2)+'\n')
            print(key,{k:row[k] for k in ['steps','end_reason','start_m','closest_m','final_m','wall_s']},flush=True)
    finally:
        if device is not None: ttnn.close_device(device)


if __name__=='__main__': main()
