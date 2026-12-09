"""Roll out one full ALOHA episode using chunks returned by the original ACT policy interface."""
import os,sys,hashlib
from multiprocessing.connection import Client
from pathlib import Path
import gymnasium as gym,gym_aloha
import numpy as np
from capture_video import Recorder
conn=Client(sys.argv[1])
out=Path(sys.argv[2]);env=gym.make('gym_aloha/AlohaTransferCube-v0',obs_type='pixels_agent_pos')
obs,_=env.reset(seed=42);n=0;success=False;mx=0.;calls=0;trace=hashlib.sha256()
rec=Recorder(out,25)
while True:
    im=obs['pixels']['top'];st=np.ascontiguousarray(obs['agent_pos'])
    if n==0:init=hashlib.sha256(im.tobytes()+st.tobytes()).hexdigest()
    conn.send(('obs',im,st));chunk=conn.recv()
    assert chunk.dtype==np.float32 and np.isfinite(chunk).all() and chunk.shape==(100,14)
    calls+=1
    for a in chunk:
        if n%2==0:rec.write(obs['pixels']['top'])
        trace.update(np.ascontiguousarray(a).tobytes())
        obs,r,t,tr,i=env.step(a);n+=1;mx=max(mx,float(r));success|=bool(i.get('is_success',t))
        if t or tr:break
    if t or tr:break
rec.write(obs['pixels']['top']);rec.close();env.close()
conn.send(('done',dict(success=success,steps=n,calls=calls,max_reward=mx,seed=42,initial_observation_sha256=init,applied_actions_sha256=trace.hexdigest(),clip=out.name)))
conn.close()
