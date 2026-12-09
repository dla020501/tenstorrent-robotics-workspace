import time
from types import SimpleNamespace
from isaacgym import gymapi
from mqe.envs.npc.go1_object import Go1Object
from mqe.envs.configs.go1_push_mid_config import Go1PushMidCfg
from mqe.envs.wrappers.go1_push_mid_wrapper import Go1PushMidWrapper
from mqe.utils.helpers import make_env
import torch
import numpy as np

def create(seed,n):
    cfg=Go1PushMidCfg()
    cfg.env.num_envs=n
    cfg.env.record_video=False
    args=SimpleNamespace(num_envs=n,seed=seed,physics_engine=gymapi.SIM_PHYSX,sim_device="cpu",device="cpu",
                         use_gpu=False,use_gpu_pipeline=False,subscenes=0,num_threads=1,headless=True)
    base,_=make_env(Go1Object,cfg,args)
    return Go1PushMidWrapper(base)

if __name__=="__main__":
    e=create(17,4)
    x=e.reset()
    print("ready",x.shape,x[0],flush=True)
    for i in range(50): x,r,d,info=e.step(torch.zeros(4,2,3))
    print("step 50",x[0],r[0],d,flush=True)
