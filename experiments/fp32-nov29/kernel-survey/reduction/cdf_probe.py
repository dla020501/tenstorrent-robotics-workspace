"""Measure the public TTNN cumulative sum against CPU using identical action probabilities."""
import json
from pathlib import Path
import torch
import ttnn

p=torch.softmax(torch.tensor([-.9,.2,1.1,-.4],dtype=torch.float32),-1)
ref=p.cumsum(-1)
rng=torch.Generator().manual_seed(199511)
for shape in [(4,6,6),(4,6,3),(4,6)]:
    torch.randn(shape,generator=rng)
u=torch.rand(4096,generator=rng)
device=ttnn.open_mesh_device(ttnn.MeshShape(1,1),physical_device_ids=[0])
try:
    probs=ttnn.from_torch(p.reshape(1,1,1,4),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
    actual=ttnn.to_torch(ttnn.cumsum(probs,dim=3)).reshape(-1)
    y=(u[:,None]>=actual[None,:]).sum(-1)
    base=(u[:,None]>=ref[None,:]).sum(-1)
    result={'scope':'Native TTNN cumsum only; inverse-CDF comparison on CPU using the measured thresholds.',
            'probabilities':p.tolist(),'cpu':ref.tolist(),'npu':actual.tolist(),'common_uniforms':u.numel(),
            'out_of_range':int((y>=4).sum()),'different':int((base!=y).sum()),'cpu_out_of_range':int((base>=4).sum())}
    print(result,flush=True)
    Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2))
finally:ttnn.close_mesh_device(device)
