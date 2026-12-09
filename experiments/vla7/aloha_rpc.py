import sys,hashlib
from multiprocessing.connection import Client
import gymnasium as gym,gym_aloha
import numpy as np
from pathlib import Path
conn=Client(sys.argv[1])
while True:
    seed=conn.recv()
    if seed is None:break
    e=gym.make('gym_aloha/AlohaTransferCube-v0',obs_type='pixels_agent_pos')
    obs,_=e.reset(seed=seed);best=0;succ=False;done=False;n=0
    digest=hashlib.sha256(obs['pixels']['top'].tobytes()+obs['agent_pos'].tobytes()).hexdigest()
    while not done:
        conn.send(('obs',obs['pixels']['top'],obs['agent_pos']))
        acts=conn.recv()
        if acts is None:break
        for a in acts:
            obs,r,term,trunc,info=e.step(a)
            best=max(best,float(r));succ=succ or bool(info.get('is_success',term));n+=1
            done=term or trunc
            if done:break
    conn.send(('done',dict(success=succ,steps=n,max_reward=best,initial_observation_sha256=digest)));e.close()
