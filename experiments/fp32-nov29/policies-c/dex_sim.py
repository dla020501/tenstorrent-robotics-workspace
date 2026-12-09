"""Independently evaluated MuJoCo ALOHA state and top/left-wrist/right-wrist RGB."""
import gymnasium as gym,gym_aloha
import numpy as np,hashlib,sys
from pathlib import Path
from multiprocessing.connection import Client
from capture_video import Recorder
con=Client(sys.argv[1])
while True:
    row=con.recv()
    if row is None:break
    seed,path=row
    env=gym.make('gym_aloha/AlohaTransferCube-v0',obs_type='pixels_agent_pos')
    obs,_=env.reset(seed=seed);phys=env.unwrapped._env.physics
    h=hashlib.sha256(phys.data.qpos.tobytes()+phys.data.qvel.tobytes()).hexdigest()
    video=Recorder(path,25);steps=0;success=False;done=False;best=0;qs=[phys.data.qpos.copy()];acts=[];rewards=[]
    while not done:
        imgs=[phys.render(height=240,width=320,camera_id=n).copy() for n in ('top','left_wrist','right_wrist')]
        con.send(('obs',imgs,np.asarray(obs['agent_pos'],np.float32),h))
        actions=con.recv()
        for act in actions:
            if steps%2==0:video.write(obs['pixels']['top'])
            obs,r,term,trunc,info=env.step(np.asarray(act,np.float32))
            steps+=1;success=success or bool(info['is_success']);done=term or trunc;best=max(best,int(r));qs.append(phys.data.qpos.copy());acts.append(act);rewards.append(r)
            if done:break
    video.write(obs['pixels']['top']);video.close()
    np.savez_compressed(Path(path).with_suffix('.npz'),qpos=qs,actions=np.asarray(acts,np.float32),reward=rewards)
    env.close();con.send(('done',success,steps,best,h))
