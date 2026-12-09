"""Passive 300-environment instrumentation. In TT mode only the deterministic policy mean is replaced via IPC."""
from pathlib import Path
import sys,runpy,hashlib,json
from multiprocessing.connection import Connection
import numpy as np
here=Path(__file__).resolve().parent
sys.path.append(str(here/'official_deps'))
from isaacgym import gymapi
import torch
from mqe.envs.npc.go1_object import Go1Object
from mqe.envs.wrappers.go1_push_mid_wrapper import Go1PushMidWrapper
from openrl.modules.ppo_module import PPOModule
from server import capture,reasons
root=here.parent
kind=sys.argv.pop(1); fd=int(sys.argv.pop(1))
seed=int(sys.argv[sys.argv.index('--seed')+1])
tag=f'author-{kind}-seed{seed}'
pipe=Connection(fd) if fd!=-1 else None
stats={}
oldreset=Go1PushMidWrapper.reset
oldcheck=Go1Object.check_termination
oldact=PPOModule.act

def reset(self,*args,**kwargs):
    obs=oldreset(self,*args,**kwargs)
    e=self.env;n=e.num_envs
    roots,dof=capture(e)
    initial=[]
    for i in range(n):
        h=hashlib.sha256()
        for arr in (roots[i],dof[i],obs[i],e.history_locomotion_obs.view(n,2,-1)[i],e.last_locomotion_action.view(n,2,-1)[i],e.last_two_locomotion_action.view(n,2,-1)[i],e.joint_pos_err_last.view(n,2,-1)[i],e.joint_vel_last.view(n,2,-1)[i]):
            h.update(np.asarray(arr).astype('<f4').tobytes())
        initial.append(h.hexdigest())
    stats.clear()
    stats.update(initial=initial,terminal=[None]*n,step=0,n=n,success=None,origin=e.env_origins.numpy().copy(),joints=e.dof_names,
                 tracked={i:([roots[i]],[dof[i]]) for i in (0,1,2,3)},init_dist=np.linalg.norm(roots[:,2,:2]-roots[:,3,:2],axis=1).tolist())
    return obs

def check(self):
    ret=oldcheck(self)
    if not stats:return ret
    stats['step']+=1
    ids=np.where(self.reset_buf.detach().numpy())[0]
    r,d=capture(self)
    flags=reasons(self)
    for i,(rs,ds) in stats['tracked'].items():
        if stats['terminal'][i] is None:
            rs.append(r[i]);ds.append(d[i])
    for i in ids:
        if stats['terminal'][i] is None:
            stats['terminal'][i]=dict(env_index=int(i),steps=stats['step'],success=bool(self.init_finished_buf[i]),flags={k:bool(v[i]) for k,v in flags.items()},
                  initial_sha256=stats['initial'][i],initial_distance_m=stats['init_dist'][i],distance_m=float(np.linalg.norm(r[i,2,:2]-r[i,3,:2])))
    stats['success']=self.init_finished_buf.numpy().copy().tolist()
    return ret

def act(self,obs,rnn_states_actor,masks,action_masks=None,deterministic=False):
    cpu,h=oldact(self,obs,rnn_states_actor,masks,action_masks,deterministic)
    if pipe is None:return cpu,h
    assert deterministic
    pipe.send((np.asarray(obs),cpu.detach().numpy()))
    tt=pipe.recv()
    return torch.from_numpy(tt),h

Go1PushMidWrapper.reset=reset
Go1Object.check_termination=check
PPOModule.act=act
runpy.run_path(str(here/'upstream/openrl_ws/test.py'),run_name='__main__')
assert all(x is not None for x in stats['terminal'])
assert stats['success']==[r['success'] for r in stats['terminal']]
report=dict(seed=seed,backend=kind,num_envs=stats['n'],steps=stats['step'],count=sum(stats['success']),
            policy_deterministic=True,checkpoint=str(sys.argv[sys.argv.index('--checkpoint')+1]),rows=stats['terminal'],captured_envs=[0,1,2,3],
            seconds_per_step=.02,device='CPU PhysX',num_threads=int(sys.argv[sys.argv.index('--num_threads')+1]),subscenes=int(sys.argv[sys.argv.index('--subscenes')+1]))
for i,(roots,dofs) in stats['tracked'].items():
    path=root/'author_runs'/f'{tag}-env{i}.npz'
    np.savez_compressed(path,root=roots,dof=dofs,joint_names=stats['joints'],origin=stats['origin'][i])
    report['rows'][i]['trajectory']=str(path.relative_to(root))
    report['rows'][i]['video']=f'author_videos/{path.stem}.mp4'
(root/'author_runs'/f'{tag}.json').write_text(json.dumps(report,indent=2))
if pipe:pipe.send(None);pipe.close()
