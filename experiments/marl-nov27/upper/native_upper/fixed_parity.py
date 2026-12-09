"""Paired inference of the trained checkpoints on previously retained native replay."""
import json,hashlib
from pathlib import Path
import sys
import numpy as np
import torch,ttnn
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from upper_rollout import UPPER,load_checkpoint,act
from upper_replay import metrics
from upper_tt import ActorTT

def main():
    xs=np.load(ROOT/'fixed_observations.npz')['obs']
    x=torch.from_numpy(xs)
    dev=ttnn.open_device(device_id=0)
    result={}
    try:
        for name in ['updated_cpu','old_hybrid','resident_cpu_primitive','resident_xla_primitive']:
            model=load_checkpoint(UPPER)
            model.models['policy'].load_state_dict(torch.load(ROOT/f'{name}.pt',weights_only=True)['policy'])
            with torch.no_grad():
                cpu=act(model,x)
                actor=ActorTT(model.models['policy'],dev)
                tt=torch.cat([actor.forward(xx) for xx in x.split(4)])
                d=((cpu*.5).clamp(-1,1)-(tt*.5).clamp(-1,1))*torch.tensor([7.,5.5])
                result[name]=dict(action=metrics(cpu,tt),subgoal_mean_m=d.norm(dim=1).mean().item(),subgoal_max_m=d.norm(dim=1).max().item())
                np.savez_compressed(ROOT/f'parity_{name}.npz',cpu=cpu.numpy(),ttnn=tt.numpy())
        obj=dict(n=len(x),obs_sha256=hashlib.sha256(xs.tobytes()).hexdigest(),weights=result)
        (ROOT.parent/'parity_ttnn.json').write_text(json.dumps(obj,indent=2)+'\n')
    finally:ttnn.close_device(dev)
if __name__=='__main__':main()
