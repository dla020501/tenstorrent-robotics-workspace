import sys,numpy as np,json,hashlib
from pathlib import Path
from multiprocessing.connection import Client
import mj_envs
from mjrl.utils.gym_env import GymEnv
from capture_video import Recorder
r=Path(__file__).resolve().parent
con=Client(sys.argv[1])
env=GymEnv('hammer-v0')
for seed in (42,43):
    np.random.seed(seed);env.reset(seed=seed)
    sim=env.env.unwrapped.sim;ref=np.load(r/'videos'/f'flow-cpu-cpu-seed{seed}.npz')['qpos'][0]
    assert np.array_equal(sim.data.qpos,ref)
    p=r/'videos'/f'flow-harness-vrl3-seed{seed}.mp4'
    video=Recorder(p,100);goals=[];n=0;ended=False
    while not ended:
        # Original VRL3 BasicAdroitEnv feeds unflipped CHW top pixels for raw-pixel policies.
        pix=sim.render(84,84,camera_name='top',device_id=0)
        q=sim.data.qpos[2:-7].astype(np.float32).copy()
        con.send(('obs',pix.transpose(2,0,1).copy(),q))
        a=con.recv()
        for _ in range(2):
            video.write(sim.render(256,256,camera_name='top',device_id=0)[::-1])
            _,_,ended,info=env.step(a)
            goals.append(bool(info['goal_achieved']));n+=1
            if ended:break
    video.write(sim.render(256,256,camera_name='top',device_id=0)[::-1]);video.close()
    con.send(('done',dict(seed=seed,success=goals[-1],ever=any(goals),n_goal_ticks=sum(goals),control_steps=n,matched_flow_initial_qpos=True,video=str(p.relative_to(r)))))
con.send(None)
