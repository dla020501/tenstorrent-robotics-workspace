"""Preserve the released OpenRL object and substitute the 21 trained actor/critic parameters for evaluation."""
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
sys.path.append(str(here/'official_deps'))
from isaacgym import gymapi
import torch
tag=sys.argv[1]
src=here/'upstream/results/10-15-23_cuboid/checkpoints/rl_model_100000000_steps/module.pt'
model=torch.load(src,map_location='cpu')
weights=torch.load(here.parent/'data'/f'{tag}-trained.pt',map_location='cpu')
for upstream,port in [('policy','actor'),('critic','critic')]:
    m=model.models[upstream]
    sd=m.state_dict()
    for key in sd:sd[key]=weights[port+'.'+key]
    m.load_state_dict(sd,strict=True)
torch.save(model,here.parent/'data'/f'{tag}-openrl-eval.pt')
