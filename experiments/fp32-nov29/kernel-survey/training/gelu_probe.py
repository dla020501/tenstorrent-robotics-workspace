import os,json,torch,ttnn
from pathlib import Path
from torch.nn import functional as F
root=Path(__file__).resolve().parent
d=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),physical_device_ids=[0])
x=torch.linspace(-5,5,1024).reshape(32,32).to(torch.bfloat16).float().requires_grad_();dy=torch.ones_like(x)
def put(a):return ttnn.from_torch(a.detach(),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=d)
tx,td=map(put,(x,dy));r={}
try:
 for name,variant in ttnn.GeluVariant.__members__.items():
  ref=F.gelu(x,approximate='tanh' if name=='Tanh' else 'none');g=torch.autograd.grad(ref,x,dy)[0]
  for phase in ('forward','backward'):
   try:
    out=ttnn.gelu(tx,variant=variant) if phase=='forward' else ttnn.gelu_bw(td,tx,variant=variant)[0]
    tt=ttnn.to_torch(out).float();target=ref.detach() if phase=='forward' else g
    diff=(target-tt).abs();r[name+'_'+phase]=dict(status='measured',numel=diff.numel(),nonfinite=(~tt.isfinite()).sum().item(),mae=diff.mean().item(),max_abs=diff.max().item())
   except Exception as e:r[name+'_'+phase]=dict(status='exception',message=str(e)[:850])
 (root/'gelu.json').write_text(json.dumps(r,indent=2,allow_nan=False));print(r)
finally:ttnn.close_mesh_device(d)
