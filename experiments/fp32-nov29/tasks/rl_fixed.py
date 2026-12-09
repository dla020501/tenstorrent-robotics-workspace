import torch,json
from pathlib import Path
from torch import nn
from vector_backend import TTBackend,TTLinear
root=Path(__file__).resolve().parent
f=torch.load(Path(__file__).parent/'strict/features.pt',weights_only=True)
be=TTBackend(device_ids=[0])
records={}
for key,path in [('pre',None),('RL4VLA','RL4VLA'),('VLA-RFT','VLA-RFT'),('RLinf-VLA','RLinf-VLA')]:
    items={'initial':f['w']} if path is None else torch.load(Path(__file__).parent/'strict'/('rl-'+path+'.pt'),weights_only=True)
    for k,w in items.items():
        layer=nn.Linear(4096,256,bias=False);layer.weight=nn.Parameter(w,requires_grad=False);head=TTLinear(layer,be)
        with torch.no_grad():
            be.enabled=False;a=head(f['x']);be.enabled=True;b=head(f['x'])
        records[key+'_'+k]=dict(mae=(a-b).abs().mean().item(),max_abs=(a-b).abs().max().item(),greedy_matches=(a.argmax(-1)==b.argmax(-1)).sum().item(),decisions=a.shape[0]*a.shape[1])
out=Path(__file__).parent/'strict/rl_same_weights.json'
out.write_text(json.dumps({'scope':'Held demonstration hidden states from six teacher-forced sequences. Fixed-weight action token logits (256 bins) on CPU and Blackhole TT-XLA FP32 vector contractions, original and both updated heads.','records':records},indent=2))
be.close()
