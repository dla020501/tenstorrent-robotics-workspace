"""Closed-loop CPU evaluation of a complete newly tuned action expert."""
from pathlib import Path
import argparse
import hashlib
import os
import json
import torch
import numpy as np
from PIL import Image
from sim_eval import evaluate
from tt_smolvla.model import load_policy
from tt_smolvla.data import BatchProcessor
R=Path(__file__).resolve().parent
source=Path('/workspace/workspace/outputs/posttrain_libero')
p=argparse.ArgumentParser();p.add_argument('trained',choices=['cpu','tt']);a=p.parse_args()
torch.set_num_threads(4);torch.manual_seed(372)
model=load_policy(source/'checkpoints/step_001000/pretrained_model')
state=torch.load(R/'generated'/f'smol_full_expert_{a.trained}.pt',weights_only=True)
with torch.no_grad():
    for n,v in model.named_parameters():
        if v.requires_grad:v.copy_(state[n])
proc=BatchProcessor(model,json.loads((source/'stats.json').read_text()))
model.eval()
rng=torch.Generator().manual_seed(42)
def action(task,img,wrist,state):
    def convert(pic):return torch.tensor(np.array(Image.fromarray(pic[:,::-1]).resize((128,128),Image.Resampling.BILINEAR)))[None]
    batch=proc(dict(task=[task],image=convert(img),image2=convert(wrist),state=torch.tensor(state)[None]))
    n=torch.randn(1,model.config.chunk_size,model.config.max_action_dim,generator=rng)
    with torch.no_grad():return proc.unnormalize(model.predict_action_chunk(dict(batch),noise=n)).clamp(-1,1)[0,:10].numpy()
row=evaluate(action,'libero_spatial')
row.update(train=a.trained,eval='cpu',scope='All 99.88M trainable action-expert parameters from complete two-step update; CPU original LeRobot evaluation, genuine 10-step receding horizon')
(R/'results'/f'smol_full_expert_roll_{a.trained}_cpu.json').write_text(json.dumps(row,indent=2)+'\n')
print(row,flush=True)
