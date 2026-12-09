"""Duplicate native closed-loop CPU execution on four original scenes to test trajectory-level repeatability."""
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import numpy as np
import torch
from eval_native import ROOT, UPPER, load_checkpoint, run
sys.path.insert(0,str(ROOT.parent))
from vector_ops import network

torch.set_num_threads(1)
tag='resident_xla_vector'
bun=torch.load(ROOT.parent/'input.pt',weights_only=True)
state=torch.load(ROOT/(tag+'.pt'),weights_only=True)['policy']
model=load_checkpoint(UPPER)
model.models['policy'].load_state_dict(state)
params=[state[k] for k in bun['policy']['names']]
opts=SimpleNamespace(mode='eval',backend='cpu',weights=tag,seed=2026,n=4,steps=8002,test_label='repeat_seed2026_cpu_'+tag)
@torch.no_grad()
def predict(x):return network(x,params)
run(opts,model,predict)
rows=[]
for i in range(4):
    first='seed2026_cpu_'+tag+f'_{i}'
    a,b=(json.loads((ROOT/(k+first+'.json')).read_text()) for k in ('','repeat_'))
    with np.load(ROOT/(first+'.npz')) as za,np.load(ROOT/('repeat_'+first+'.npz')) as zb:
        exact={k:bool(np.array_equal(za[k],zb[k])) for k in ['obs','action','reward','frames_t','waypoint','root','dof','next_obs','done','final','origin']}
    rows.append(dict(slot=i,initial_hash=a['start_sha256'],start_hash_matches=a['start_sha256']==b['start_sha256'],steps=[a['steps'],b['steps']],success=[a['success'],b['success']],exact=exact))
(ROOT.parent/'repeat_cpu.json').write_text(json.dumps(rows,indent=2)+'\n')
