"""Independently compare reconstructed modules against the unmodified upstream OpenRL call on real observations."""
from pathlib import Path
import json
import torch
from mapush_policy import Policy,WEIGHTS
from openrl_checkpoint import load_checkpoint
from run_experiment import metric

if __name__ == "__main__":
    torch.set_num_threads(1)
    model=load_checkpoint(WEIGHTS)
    pi=Policy()
    for dataset,filename in (("rollout_training_cpu.pt","openrl-reference.json"),("native-batch-cpu.pt","native-openrl-reference.json")):
        x=torch.load(Path(__file__).resolve().parent/'data'/dataset,weights_only=True)['obs']
        mask=torch.ones(len(x),1)
        hidden=torch.zeros(len(x),1,64)
        with torch.no_grad():
            original,_=model.act(x,hidden,mask,deterministic=True)
            v=model.get_values(x,hidden,mask)
            if isinstance(v,tuple): v=v[0]
            result=dict(package='OpenRL 0.2.0',dataset=dataset,measured_observations=len(x),actor=metric(original,pi.mean(x)),critic=metric(v,pi.value(x)))
            (Path('data')/filename).write_text(json.dumps(result,indent=2))
            print(result)
