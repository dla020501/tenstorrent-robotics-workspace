"""Isolate errors of each native actor stage with identical, physical held-out inputs."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
import ttnn
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from upper_rollout import UPPER,load_checkpoint
from upper_replay import metrics
from upper_tt import ActorTT


def main():
    torch.set_num_threads(1)
    states=np.concatenate([np.load(ROOT/f'eval_cpu_released_{i}.npz')['obs'] for i in range(4)])
    x=torch.from_numpy(states)
    policy=load_checkpoint(UPPER).models['policy']
    fc1,fc3=policy.base.mlp.fc1,policy.base.mlp.fc3
    funcs=[fc1[0],fc1[1],fc1[2],fc3[0],fc3[1],policy.act.action_out.fc_mean]
    labels=['first_linear','relu','first_layer_norm','second_linear','second_layer_norm','action_linear']
    result=dict(input_sha256=hashlib.sha256(states.tobytes()).hexdigest(),rows=len(states),stages={})
    dev=ttnn.open_device(device_id=0)
    try:
        actor=ActorTT(policy,dev)
        tf=[lambda a:actor.linear(a,actor.fc1),ttnn.relu,lambda a:ttnn.layer_norm(a,**actor.ln1),
            lambda a:actor.linear(a,actor.fc3),lambda a:ttnn.layer_norm(a,**actor.ln3),lambda a:actor.linear(a,actor.head)]
        isolated=[[] for _ in labels]
        cascade=[[] for _ in labels]
        ref=[[] for _ in labels]
        impacts=[[] for _ in labels]
        with torch.no_grad():
            for xx in x.split(4):
                host=xx
                tt=actor.put(xx)
                for i,(f,t) in enumerate(zip(funcs,tf)):
                    only=ttnn.to_torch(t(actor.put(host)))
                    host=f(host)
                    ref[i].append(host)
                    isolated[i].append(only)
                    downstream=only
                    for later in funcs[i+1:]: downstream=later(downstream)
                    impacts[i].append(downstream)
                    tt=t(tt)
                    cascade[i].append(ttnn.to_torch(tt))
            final=torch.cat(ref[-1])
            for i,key in enumerate(labels):
                result['stages'][key]=dict(
                    isolated_stage_output=metrics(torch.cat(ref[i]),torch.cat(isolated[i])),
                    cascaded_output=metrics(torch.cat(ref[i]),torch.cat(cascade[i])),
                    action_with_only_this_stage_on_tt=metrics(final,torch.cat(impacts[i])))
        (ROOT/'precision_stages.json').write_text(json.dumps(result,indent=2)+'\n')
        print([(k,round(v['action_with_only_this_stage_on_tt']['mae'],7)) for k,v in result['stages'].items()])
    finally:ttnn.close_device(dev)


if __name__=='__main__':main()
