"""Run the authors' upper wrapper, using CPU tensors and the traced author command network."""
from pathlib import Path
import sys
import types
from types import SimpleNamespace
from isaacgym import gymapi
import torch
import numpy as np
from mqe.envs.npc.go1_object import Go1Object
from mqe.envs.configs.go1_push_upper_config import Go1PushUpperCfg
from mqe.utils.helpers import make_env

ROOT=Path(__file__).resolve().parent


def cpu_module(name,path,replace):
    text=path.read_text()
    for before,after in replace:
        if before not in text: raise ValueError(before)
        text=text.replace(before,after)
    mod=types.ModuleType(name)
    mod.__file__=str(path)
    mod.__package__=name.rpartition('.')[0]
    sys.modules[name]=mod
    exec(compile(text,str(path),'exec'),mod.__dict__)
    return mod


def upper_class():
    wt=Path.cwd()/'mqe/envs/wrappers'
    cpu_module('mqe.envs.wrappers.utils.trajectory', wt/'utils/trajectory.py',[("device='cuda'","device='cpu'")])
    mod=cpu_module('mqe.envs.wrappers.go1_push_upper_wrapper',wt/'go1_push_upper_wrapper.py',[
        ('from openrl.modules.ppo_module import PPOModule',''),
        ('"cuda"','"cpu"'),("'cuda:0'","'cpu'"),('.cuda()','.cpu()')])
    def load_command(self):
        self.rnn_states_command=np.zeros((self.num_envs*self.num_agents,1,64))
        self.mask_command=np.ones((self.num_envs*self.num_agents,1))
        self.command_action_space=mod.spaces.Box(low=-1,high=1,shape=(3,),dtype=float)
        network=torch.jit.load(str(ROOT/'mid_mean.jit'),map_location='cpu').eval()
        class Command:
            def act(self, obs, states, mask,deterministic):
                with torch.no_grad():
                    return network(torch.as_tensor(obs,dtype=torch.float32)),states
        self.command_module=Command()
    mod.Go1PushUpperWrapper._prepare_command_policy=load_command
    return mod.Go1PushUpperWrapper


def create(seed, n):
    cls=upper_class()
    cfg=Go1PushUpperCfg()
    cfg.env.num_envs=n
    cfg.env.record_video=False
    args=SimpleNamespace(num_envs=n,seed=seed,physics_engine=gymapi.SIM_PHYSX,sim_device='cpu',device='cpu',
                         use_gpu=False,use_gpu_pipeline=False,subscenes=0,num_threads=1,headless=True)
    base,_=make_env(Go1Object,cfg,args)
    w=cls(base)
    return w


if __name__=='__main__':
    env=create(0,2)
    x=env.reset()
    print('NATIVE READY',x.shape, x[0],flush=True)
    for i in range(50):
        x,r,d,info=env.step(torch.zeros(2,1,2))
    print('NATIVE STEP50',x[0],r[0],d,flush=True)
