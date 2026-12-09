"""Replay every recorded native Adroit command at its actual control interval and verify the recorded states."""
from pathlib import Path
import json,sys,os
import numpy as np
from capture_video import Recorder
from mjrl.utils.gym_env import GymEnv
import mj_envs
root=Path(__file__).resolve().parent
rows=json.loads((root/'records/flow-roll.json').read_text())
assert len(rows)==8
out=[]
for row in rows:
    env=GymEnv('hammer-v0')
    np.random.seed(row['seed']);env.reset(seed=row['seed']);sim=env.env.unwrapped.sim
    dt=float(sim.model.opt.timestep*env.env.unwrapped.frame_skip)
    rates=max(1,round(1/dt))
    archive=np.load(root/row['state_trajectory']);actions=archive['actions'];qs=archive['qpos']
    path=root/'videos'/('native-'+Path(row['video']).name);rec=Recorder(path,rates)
    matches=0;reward=[];ever=False
    for step,action in enumerate(actions):
        if step%6==0:
            assert np.array_equal(qs[step//6],sim.data.qpos),('replay state mismatch',step)
            matches+=1
        rec.write(sim.render(256,256,camera_name='top',device_id=0)[::-1])
        _,r,done,info=env.step(action);reward.append(r);ever|=bool(info['goal_achieved'])
    rec.write(sim.render(256,256,camera_name='top',device_id=0)[::-1]);rec.close()
    assert matches==len(qs) and len(actions)==200 and bool(info['goal_achieved'])==row['success'] and np.array_equal(reward,archive['rewards'])
    out.append(dict(train=row['train'],eval=row['eval'],seed=row['seed'],video=str(path.relative_to(root)),native_control_dt=dt,fps=rates,frames=len(actions)+1,exact_qpos=matches,rewards_equal=True,success=bool(info['goal_achieved'])))
    (root/'records/flow-videos.json').write_text(json.dumps(out,indent=2))
