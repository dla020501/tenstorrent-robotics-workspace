"""CPU-only MuJoCo renderer/physics worker; policy computations are external."""
import os
os.environ['MUJOCO_GL']='egl'
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import json
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import imageio.v2 as imageio
import robosuite as suite
from robosuite.controllers import load_controller_config
from experiments.rdt2_sim.bridge import poses,decode_chunk,encode_targets,controller_action


class LiftWorld:
    def __init__(self):
        self.env=suite.make('TwoArmLift',robots=['UR5e','UR5e'],env_configuration='single-arm-opposed',
            controller_configs=load_controller_config(default_controller='OSC_POSE'),has_renderer=False,
            has_offscreen_renderer=True,use_camera_obs=False,control_freq=30,horizon=600,
            reward_shaping=True,gripper_types=['Robotiq85Gripper','Robotiq85Gripper'],initialization_noise=None,hard_reset=False)
        self.root=Path('/data/s2/minseok/rdt2-assets/evidence/three_hour_20261108/simulation')
        self.video=None

    def reset(self,seed,label):
        if self.video is not None:self.video.close()
        np.random.seed(seed);self.obs=self.env.reset();self.seed=seed;self.steps=0;self.query=0
        self.directory=self.root/label/f'seed_{seed}';self.directory.mkdir(parents=True,exist_ok=True)
        self.video=imageio.get_writer(self.directory/'rollout.mp4',fps=5,codec='libx264',quality=7)
        self.handles=[self.obs[f'handle{i}_xpos'].copy() for i in range(2)]
        yaw=Rotation.from_quat(self.obs['pot_quat']).as_euler('xyz')[2]
        rz=Rotation.from_euler('z',yaw).as_matrix();self.expert_orientations=[rz@p[:3,:3] for p in poses(self.env)]
        self.metrics={'seed':seed,'label':label,'success':False,'success_step':None,'stable_success':False,
            'consecutive_lift_and_both_grasp_frames':0,'max_consecutive_lift_and_both_grasp_frames':0,'max_lift_m':0.,
            'max_reward':0.,'reward_sum':0.,'grasp_steps':[0,0],'both_grasp_steps':0,'clipped_controller_arm_steps':0,
            'nonfinite_action_values':0,'initial_state_qpos':self.env.sim.data.qpos.tolist(),
            'task':'robosuite TwoArmLift twoUR5e Robotiq85','control_hz':30,'horizon':600,
            'scope':'Closed-loop simulated task; real-data checkpoint is out of distribution.'}
        self.record_frame();return self.observation()

    def record_frame(self):
        self.video.append_data(self.env.sim.render(640,480,camera_name='agentview')[::-1])

    def observation(self):
        frames=[self.env.sim.render(384,384,camera_name=f'robot{i}_eye_in_hand')[::-1] for i in range(2)]
        path=self.directory/f'observation_{self.query:03d}.jpg'
        Image.fromarray(np.concatenate(frames,axis=1)).save(path,quality=95)
        return {'image':str(path),'instruction':'Lift the pot with both hands.','steps':self.steps,
            'done':self.steps>=600 or self.metrics['stable_success'],'metrics':self.metrics}

    def chunk(self,actions):
        actions=np.asarray(actions,dtype=np.float32);anchors=poses(self.env);targets=decode_chunk(anchors,actions)
        np.savez_compressed(self.directory/f'action_{self.query:03d}.npz',actions=actions,anchors=np.stack(anchors))
        start=time.monotonic()
        for frame in range(24):
            control,clipped=controller_action(self.env,[t[frame] for t in targets],actions[frame,[9,19]])
            self.obs,reward,done,info=self.env.step(control);self.steps+=1
            elevation=float(self.env.sim.data.site_xpos[self.env.pot_center_id][2]-self.env.pot.top_offset[2]-self.env.sim.data.site_xpos[self.env.table_top_id][2])
            grasps=[bool(self.env._check_grasp(gripper=self.env.robots[i].gripper,object_geoms=getattr(self.env.pot,f'handle{i}_geoms'))) for i in range(2)]
            self.metrics['max_lift_m']=max(self.metrics['max_lift_m'],elevation)
            self.metrics['max_reward']=max(self.metrics['max_reward'],float(reward));self.metrics['reward_sum']+=float(reward)
            self.metrics['grasp_steps']=[a+int(b) for a,b in zip(self.metrics['grasp_steps'],grasps)]
            self.metrics['both_grasp_steps']+=int(all(grasps));self.metrics['clipped_controller_arm_steps']+=clipped
            if self.steps%6==0:self.record_frame()
            raw_success=bool(self.env._check_success())
            if raw_success and not self.metrics['success']:
                self.metrics['success']=True;self.metrics['success_step']=self.steps
            self.metrics['consecutive_lift_and_both_grasp_frames']=(self.metrics['consecutive_lift_and_both_grasp_frames']+1) if raw_success and all(grasps) else 0
            self.metrics['max_consecutive_lift_and_both_grasp_frames']=max(self.metrics['max_consecutive_lift_and_both_grasp_frames'],self.metrics['consecutive_lift_and_both_grasp_frames'])
            self.metrics['stable_success']=self.metrics['max_consecutive_lift_and_both_grasp_frames']>=15
            if self.metrics['stable_success']:break
            if done:break
        self.query+=1;self.metrics.update(steps=self.steps,policy_queries=self.query,last_chunk_physics_render_seconds=time.monotonic()-start)
        (self.directory/'metrics.json').write_text(json.dumps(self.metrics,indent=2)+'\n')
        if self.metrics['stable_success'] or self.steps>=600:self.video.close();self.video=None
        return self.observation()

    def expert_chunk(self):
        anchors=poses(self.env);targets=[[],[]];widths=[]
        for offset in range(24):
            step=self.steps+offset
            for arm in range(2):
                target=np.eye(4);target[:3,:3]=self.expert_orientations[arm]
                target[:3,3]=self.handles[arm]
                target[2,3]+=.08 if step<60 else .0 if step<390 else min(.22,(step-390)*.002)
                targets[arm].append(target)
            widths.append([.088 if step<120 else 0.]*2)
        targets=[np.stack(t) for t in targets];actions=encode_targets(anchors,targets,np.array(widths))
        decoded=decode_chunk(anchors,actions)
        assert max(float(np.max(np.abs(a-b))) for a,b in zip(decoded,targets))<1e-5
        return actions


def main():
    world=LiftWorld()
    for line in sys.stdin:
        request=json.loads(line)
        if request['command']=='reset':result=world.reset(request['seed'],request['label'])
        elif request['command']=='chunk':result=world.chunk(request['actions'])
        elif request['command']=='expert':result=world.chunk(world.expert_chunk())
        elif request['command']=='close':break
        else:raise ValueError(request['command'])
        print(json.dumps(result),flush=True)
    if world.video is not None:world.video.close()
    world.env.close()


if __name__=='__main__':main()
