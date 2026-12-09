"""Python 3.8 server for the author's actual Isaac Gym env. Replies contain real PhysX poses."""
import os
import sys
from multiprocessing.connection import Connection
from upper_env38 import create
import hashlib
import torch
import numpy as np

def capture(e):
    n=e.num_envs
    state=e.all_root_states.view(n,-1,13).detach().numpy().copy()
    dofs=e.dof_state.view(n,24,2).detach().numpy().copy()
    return state,dofs

def reasons(e):
    n=e.num_envs
    names=("r_term_buff","p_term_buff","z_wave_term_buff","collision_term_buff","value_exception_buf","time_out_buf","finished_buf")
    return {k:getattr(e,k).reshape(n).bool().numpy().copy() for k in names if hasattr(e,k)}

def run():
    fd,n,seed=map(int,sys.argv[1:4])
    conn=Connection(fd)
    env=create(seed,n)
    base=env.env
    obs=env.reset()
    root,dof=capture(base)
    initial=[]
    for i in range(n):
        h=hashlib.sha256()
        fields=[root[i],dof[i],base.history_locomotion_obs.view(n,2,-1)[i],base.last_locomotion_action.view(n,2,-1)[i],
                base.last_two_locomotion_action.view(n,2,-1)[i],base.joint_pos_err_last.view(n,2,-1)[i],base.joint_vel_last.view(n,2,-1)[i]]
        fields.extend([env.final_target_pos[i],env.obs1_pos[i],env.obs2_pos[i],env.trajectory[i],obs[i]])
        for v in fields:h.update(np.asarray(v).astype('<f4').tobytes())
        initial.append(h.hexdigest())
    conn.send(dict(obs=obs.numpy(),root=root,dof=dof,origins=base.env_origins.numpy(),init=initial,joint_names=base.dof_names,final=env.final_target_pos.numpy().copy()))
    # Author's base class auto-resets completed envs; capture the original state just before that reset.
    original=base.reset_idx
    terminal={}
    def before_reset(ids):
        if len(ids):
            r,q=capture(base)
            f=reasons(base)
            for i in ids.tolist():
                terminal[i]=(r[i],q[i],{k:bool(v[i]) for k,v in f.items()})
        original(ids)
    base.reset_idx=before_reset
    while True:
        action=conn.recv()
        if action is None:break
        terminal.clear()
        # Same arithmetic as the authors' OpenRL adapter. Env.step applies the second scale.
        action=torch.from_numpy(.5*action).clamp(-1,1)
        obs,reward,done,info=env.step(action)
        root,dof=capture(base)
        flags=reasons(base)
        for i,(r,q,f) in terminal.items():
            root[i]=r
            dof[i]=q
            for k,v in f.items():flags[k][i]=v
        conn.send(dict(obs=obs.numpy(),reward=reward.numpy(),done=done.numpy(),root=root,dof=dof,flags=flags,
                       waypoint=env.Planner.next_planning_position.numpy().copy()))
    base.gym.destroy_sim(base.sim)
    conn.close()

if __name__=="__main__":run()
