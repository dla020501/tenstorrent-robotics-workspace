"""One-step error on fixed held-out physical observations, including original OpenRL reference."""
import hashlib
import json

import numpy as np
import torch
import ttnn
from upper_rollout import ROOT,UPPER,act,load_checkpoint
from upper_tt import ActorTT


def metrics(a,b):
    diff=a-b
    return dict(mae=diff.abs().mean().item(),max_abs=diff.abs().max().item(),
                rmse=diff.square().mean().sqrt().item(),cosine=torch.nn.functional.cosine_similarity(
                a.flatten(),b.flatten(),dim=0).item(),pcc=torch.corrcoef(torch.stack([a.flatten(),b.flatten()]))[0,1].item())


def main():
    torch.set_num_threads(1)
    x=torch.from_numpy(np.concatenate([np.load(ROOT/f'eval_cpu_released_{seed}.npz')['obs'] for seed in (0,1)]))
    result=dict(observation_rows=len(x),obs_sha256=hashlib.sha256(x.numpy().tobytes()).hexdigest(),weights={})
    device=ttnn.open_device(device_id=0)
    try:
        for label in ('released','updated_cpu','updated_tt'):
            model=load_checkpoint(UPPER)
            if label!='released': model.models['policy'].load_state_dict(torch.load(ROOT/f'{label}.pt',weights_only=True)['policy'])
            actor=ActorTT(model.models['policy'],device)
            with torch.no_grad():
                ref=act(model,x)
                # Serial rollout batch size = 1, for the same arithmetic path as the actual robot controller.
                pred=torch.cat([actor.forward(obs[None]) for obs in x])
                subref=(.5*ref).clamp(-1,1)*torch.tensor([7.,5.5])+torch.tensor([7.,0.])
                subtt=(.5*pred).clamp(-1,1)*torch.tensor([7.,5.5])+torch.tensor([7.,0.])
                d=torch.linalg.vector_norm(subref-subtt,dim=1)
                result['weights'][label]=dict(action=metrics(ref,pred),subgoal_mean_distance_m=d.mean().item(),
                                     subgoal_max_distance_m=d.max().item(),finite=bool(torch.isfinite(pred).all().item()))
                np.savez_compressed(ROOT/f'replay_{label}.npz',cpu=ref.numpy(),tt=pred.numpy())
        checkpoints=[torch.load(ROOT/f'updated_{b}.pt',weights_only=True) for b in ('cpu','tt')]
        result['trained_parameter_differences']={}
        for tag in ('policy','critic'):
            mod=load_checkpoint(UPPER)
            names=[name for name,p in mod.models[tag].named_parameters() if p.requires_grad]
            c,t=[torch.cat([ck[tag][k].flatten() for k in names]) for ck in checkpoints]
            result['trained_parameter_differences'][tag]=dict(**metrics(c,t),l2=torch.linalg.vector_norm(c-t).item())
        (ROOT/'replay.json').write_text(json.dumps(result,indent=2)+'\n')
        print(result)
    finally: ttnn.close_device(device)


if __name__=='__main__': main()
