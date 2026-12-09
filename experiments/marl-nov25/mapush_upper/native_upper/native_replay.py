"""Paired inference output on native Isaac Gym observations, using the native vectorization width."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
import ttnn
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from upper_rollout import act, UPPER, load_checkpoint
from upper_tt import ActorTT
from upper_replay import metrics
import hashlib


def main():
    torch.set_num_threads(1)
    states=[np.load(ROOT/f'eval_cpu_released_{i}.npz')['obs'] for i in range(4)]
    x=torch.from_numpy(np.concatenate(states))
    result=dict(rows=len(x),sha256=hashlib.sha256(x.numpy().tobytes()).hexdigest(),weights={})
    dev=ttnn.open_device(device_id=0)
    try:
        for k in ['released','updated_cpu','updated_tt']:
            mod=load_checkpoint(UPPER)
            if k!='released': mod.models['policy'].load_state_dict(torch.load(ROOT/f'{k}.pt',weights_only=True)['policy'])
            with torch.no_grad():
                ref=act(mod,x)
                actor=ActorTT(mod.models['policy'],dev)
                pred=torch.cat([actor.forward(batch) for batch in x.split(4)])
                s1=(.5*ref).clamp(-1,1)*torch.tensor([7.,5.5])
                s2=(.5*pred).clamp(-1,1)*torch.tensor([7.,5.5])
                d=(s1-s2).norm(dim=1)
                result['weights'][k]=dict(action=metrics(ref,pred),subgoal_mean_m=d.mean().item(),subgoal_max_m=d.max().item())
                np.savez_compressed(ROOT/f'replay_{k}.npz',cpu=ref.numpy(),tt=pred.numpy())
        (ROOT/'replay.json').write_text(json.dumps(result,indent=2)+'\n')
    finally: ttnn.close_device(dev)


if __name__=='__main__': main()
