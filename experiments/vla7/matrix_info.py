import torch
from pathlib import Path
root=Path(__file__).parent
for k,p in [('human','downloads/HumanVLA/student.pth'),('merge','downloads/MergeVLA-LIBERO/Object/action_head--checkpoint.pt')]:
 d=torch.load(p,weights_only=True,map_location='cpu');print(k,list(d)[:12]); 
 for n,x in list(d.items())[:8]:
  if isinstance(x,dict):print(n,list(x)[:6])
 if k=='merge':print([(n,tuple(t.shape)) for n,t in d.items() if 'model.fc2' in n or 'model.layer_norm2' in n][:12])
 if k=='human':
  for n,dd in d.items():
   if isinstance(dd,dict):print(n,[(m,tuple(t.shape)) for m,t in dd.items() if isinstance(t,torch.Tensor) and ('prop_normalizer' in m or 'text_pre' in m or 'actor_mlp.3' in m)][:13])
