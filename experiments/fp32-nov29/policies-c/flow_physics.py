import sys,math
from multiprocessing.connection import Client
from collections import deque
from pathlib import Path
from capture_video import Recorder
import numpy as np
import mj_envs
from mjrl.utils.gym_env import GymEnv
con=Client(sys.argv[1])
e=GymEnv('hammer-v0')
def observation():
    sim=e.env.unwrapped.sim
    cam=sim.model.camera_name2id('top')
    rgb,depth=sim.render(84,84,camera_name='top',depth=True,device_id=0)
    rgb=rgb[::-1];depth=depth[::-1]
    near=sim.model.vis.map.znear*sim.model.stat.extent;far=sim.model.vis.map.zfar*sim.model.stat.extent
    z=near/(1-depth*(1-near/far))
    f=42/math.tan(math.radians(sim.model.cam_fovy[cam])*.5)
    yy,xx=np.mgrid[:84,:84]
    pos=np.stack(((xx-42)*z/f,(yy-42)*z/f,z),-1).reshape(-1,3)
    # The upstream generator indexes camera transforms by the index within cam_names.
    rotation=sim.model.cam_mat0[0].reshape(3,3)@np.diag([1,-1,-1])
    pos=pos@rotation.T+sim.model.body_pos[sim.model.cam_bodyid[0]]
    v=2**-.5
    pos=pos@np.array([[1,0,0],[0,v,v],[0,-v,v]]).T+[0,0,1]
    mask=((pos>[-10,-10,-.099])&(pos<[10,10,10])).all(axis=1)
    pos=pos[mask].astype('float32');rgb=rgb.reshape(-1,3)[mask]
    if len(pos)<=512: points=np.pad(np.c_[pos,rgb],((0,512-len(pos)),(0,0)))
    else:
        ids=np.empty(512,dtype=int);ids[0]=0;dist=np.full(len(pos),np.inf,dtype='float32')
        for i in range(1,512):
            diff=pos-pos[ids[i-1]];np.minimum(dist,np.einsum('ij,ij->i',diff,diff),out=dist);ids[i]=np.argmax(dist)
        points=np.c_[pos[ids],rgb[ids]]
    return points.astype('float32'),sim.data.qpos[2:-7].astype('float32').copy()
while True:
    msg=con.recv()
    if msg=='stop':break
    tag,seed,path=msg
    video=Recorder(str(path),20);states=[];rewards=[];action_history=[]
    np.random.seed(seed);e.reset(seed=seed)
    sim=e.env.unwrapped.sim
    initial=observation();history=deque([initial,initial],maxlen=2);done=False;n=0;won=False
    while not done and n<300:
        video.write(sim.render(256,256,camera_name='top',device_id=0)[::-1]);states.append(sim.data.qpos.copy())
        con.send(('obs',*[np.stack(v) for v in zip(*history)]));actions=con.recv()
        for a in actions:
            for _ in range(2):
                _,reward,done,info=e.step(np.asarray(a,dtype='float32'));rewards.append(reward);action_history.append(a);won=won or bool(info['goal_achieved'])
            n+=1;history.append(observation())
            if done or n>=300:break
    video.close();np.savez_compressed(str(Path(path).with_suffix('.npz')),qpos=states,rewards=rewards,actions=np.asarray(action_history,dtype=np.float32))
    con.send(('done',bool(info['goal_achieved']),won,n,len(rewards)))
