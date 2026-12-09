"""Preserve 16 logical tokens under the 32-wide TTNN embedding-backward kernel requirement."""
import torch,ttnn,json
from pathlib import Path
r=Path(__file__).parent;torch.manual_seed(905)
ind=(torch.arange(16)%5)[None];w=torch.zeros(64,32,requires_grad=True)
gy=(torch.randint(-16,17,(16,32)).float()/8).to(torch.bfloat16).float();torch.nn.functional.embedding(ind,w).backward(gy[None]);ref=w.grad
d=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),physical_device_ids=[0])
def ten(v,dt,lay):return ttnn.from_torch(v,dtype=dt,layout=lay,device=d)
try:
 padded_ids=torch.nn.functional.pad(ind,(0,16));pad_gy=torch.nn.functional.pad(gy,(0,0,0,16),value=0).reshape(1,1,32,32)
 tw=ten(w.detach(),ttnn.bfloat16,ttnn.TILE_LAYOUT);tg=ten(pad_gy,ttnn.bfloat16,ttnn.TILE_LAYOUT);ti=ten(padded_ids,ttnn.uint32,ttnn.ROW_MAJOR_LAYOUT)
 out=ttnn.to_torch(ttnn.embedding_bw(ti,tw,tg,dtype=ttnn.bfloat16)).float().reshape(64,32)
 diff=(out-ref).abs();(r/'embedding-padding.json').write_text(json.dumps(dict(logical_length=16,padded_length=32,padding_id=0,padded_gradient=0,components=out.numel(),mismatched=(diff!=0).sum().item(),mae=diff.mean().item(),max_abs=diff.max().item(),row_zero_error=diff[0].max().item()),indent=2))
finally:ttnn.close_mesh_device(d)
