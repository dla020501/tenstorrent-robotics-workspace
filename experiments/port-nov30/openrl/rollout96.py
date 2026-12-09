"""Paired control. Start from an unmodified OpenVLA action head and log all token prefixes."""
import hashlib
import json
import os
import sys
import subprocess
import tempfile
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer
from torch import nn

root = Path('/data/s2/minseok/vla7')
out = Path(__file__).resolve().parent/'trained96'
old = Path('/data/s2/minseok/fp32-nov29/tasks')
base = root/'downloads/openvla-7b-finetuned-libero-spatial'
sys.path.insert(0, str(root/'src/openvla/prismatic/extern'))
from hf.modeling_prismatic import OpenVLAForActionPrediction, OpenVLAConfig
from hf.processing_prismatic import PrismaticImageProcessor

torch.set_num_threads(10)
torch.set_float32_matmul_precision('highest')
model = OpenVLAForActionPrediction.from_pretrained(base, config=OpenVLAConfig.from_pretrained(base),torch_dtype=torch.float32,attn_implementation='eager',low_cpu_mem_usage=True).eval().requires_grad_(False)
tokenizer=AutoTokenizer.from_pretrained(base)
pp=PrismaticImageProcessor.from_pretrained(base)
features=torch.load(old/'strict/features.pt',weights_only=True)
heads={'original': features['w'], '96-updates': torch.load(out.parent/'long-tt-96.pt',weights_only=True)}
for name in ['OpenVLA','RL4VLA','VLA-RFT','RLinf-VLA']:
    for arm,w in torch.load(old/'strict'/('rl-'+name+'.pt'),weights_only=True).items():
        heads[name+'/'+arm]=w
assert torch.equal(heads['original'],model.language_model.lm_head.weight[31744:32000])
class Split(nn.Module):
    def __init__(self,full):
        super().__init__()
        self.full=full
        self.prefixes=[]
        self.other=[]
        self.tokens=[]
        self.mismatches={name:0 for name in heads}
    def forward(self,h):
        h=h[:,-1:].contiguous()
        full=self.full(h)
        outside=full.clone()
        outside[...,31744:32000]=-torch.inf
        self.other.append(torch.max(outside.reshape(-1),0))
        base_logits=full.clone()
        base_logits[...,31744:32000]=nn.functional.linear(h,heads['96-updates'])
        choice=base_logits.argmax(-1).item()
        for name,w in heads.items():
            logits=full.clone()
            logits[...,31744:32000]=nn.functional.linear(h,w)
            self.mismatches[name]+=int(logits.argmax(-1).item()!=choice)
        self.tokens.append(choice)
        self.prefixes.append(h.reshape(1,-1).clone())
        return base_logits
head=Split(model.language_model.lm_head)
model.language_model.lm_head=head
env=dict(os.environ,LIBERO_CONFIG_PATH='/data/s2/minseok/vla-jepa/rollout-sim-config',PYTHONPATH='/workspace/workspace/third_party/LIBERO',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',EGL_PLATFORM='surfaceless',LIBGL_ALWAYS_SOFTWARE='1',OPENBLAS_NUM_THREADS='1',LP_NUM_THREADS='2',OMP_NUM_THREADS='1')
env.pop('LD_LIBRARY_PATH',None)
result={'fixture':'LIBERO Spatial task 0, initial state 0, env seed 7, ten dummy steps, 250-step cap; Blackhole 96-update weights; frozen FP32 backbone and default CPU projection.','initial_state':0,'seed':7,'backbone':str(base.name),'scope':'greedy non-action full-vocabulary logits and all nine eligible CPU heads computed at each prefix','actions':[]}
def save_prefixes():
    torch.save(dict(x=torch.cat(head.prefixes),outside=torch.tensor([v.values.item() for v in head.other]),outside_token=torch.tensor([v.indices.item() for v in head.other]),chosen=torch.tensor(head.tokens)),out/'rollout-prefixes.pt')
    result['token_mismatches_on_base_prefixes']=head.mismatches
    result['prefix_count']=len(head.tokens)
    (out/'new-control.json').write_text(json.dumps(result,indent=2))
with tempfile.TemporaryDirectory() as tmp, Listener(tmp+'/sock') as l, open(out/'env.log','w') as log:
    sim=subprocess.Popen(['/data/s2/minseok/vla-jepa/rollout-sim-venv/bin/python',str(old/'rl_sim.py'),tmp+'/sock','libero_spatial',str(out/'openvla-trained96.mp4')],env=env,stdout=log,stderr=log)
    with l.accept() as c:
        c.send('start')
        while True:
            row=c.recv()
            if row[0]=='done':
                result.update(success=row[1],steps=row[2])
                c.send('stop')
                break
            _,task,img,wrist,state=row
            if not result['actions']:
                result['initial_observation_sha256']=hashlib.sha256(img.tobytes()+wrist.tobytes()+state.tobytes()).hexdigest()
                assert result['initial_observation_sha256']==json.loads((old/'strict/rl_roll_both.json').read_text())['rollouts'][0]['initial_observation_sha256']
            im=Image.fromarray(img).resize((224,224),Image.Resampling.LANCZOS).crop((6,6,218,218)).resize((224,224),Image.Resampling.BILINEAR)
            ids=tokenizer('In: What action should the robot take to '+task.lower()+'?\nOut:',return_tensors='pt').input_ids
            if ids[0,-1]!=29871: ids=torch.cat([ids,torch.tensor([[29871]])],dim=1)
            with torch.inference_mode():
                model.predict_action(input_ids=ids,pixel_values=pp(im,return_tensors='pt')['pixel_values'].float(),unnorm_key='libero_spatial',do_sample=False)
            t=torch.tensor(head.tokens[-7:]);bins=torch.as_tensor(model.bin_centers,dtype=torch.float32)
            norm=bins[(model.vocab_size-t-1).clamp(0,len(bins)-1)]
            stats=model.get_action_stats('libero_spatial');hi,lo=(torch.tensor(stats[k],dtype=torch.float32) for k in ('q99','q01'))
            a=torch.where(torch.tensor(stats['mask']),(.5*(norm+1))*(hi-lo)+lo,norm).numpy()
            a[6]=-np.sign(2*a[6]-1)
            c.send(a[None].tolist())
            result['actions'].append(a.tolist())
            if len(result['actions'])%5==0:
                save_prefixes();print('Completed steps',len(result['actions']),flush=True)
    assert sim.wait()==0
save_prefixes()
result['mp4_sha256']=hashlib.sha256((out/'openvla-trained96.mp4').read_bytes()).hexdigest()
result['comparison_mp4_sha256']={p.stem:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((old/'videos').glob('*.mp4')) if p.stem.split('-')[0] in ('RL4VLA','RLinf','VLA','OpenVLA')}
(out/'new-control.json').write_text(json.dumps(result,indent=2))
