import json,os
from pathlib import Path
import torch,ttnn
torch.manual_seed(17)
torch.set_num_threads(1)
device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),physical_device_ids=[0])
qkv=[torch.randn(1,2,128,64) for _ in range(3)]
report={'shape':list(qkv[0].shape),'seed':17,'chip':os.environ['TT_VISIBLE_DEVICES'],'forward_only':True,'rows':{}}
try:
    for name,host_dtype,dtype in [('bf16',torch.bfloat16,ttnn.bfloat16),('fp32',torch.float32,ttnn.float32)]:
        try:
            host=[v.to(host_dtype) for v in qkv]
            ref=torch.nn.functional.scaled_dot_product_attention(*[v.float() for v in host],is_causal=True)
            inputs=[ttnn.from_torch(v,dtype=dtype,layout=ttnn.TILE_LAYOUT,device=device) for v in host]
            out=ttnn.transformer.scaled_dot_product_attention(*inputs,is_causal=True)
            a=ttnn.to_torch(out).float();delta=(ref-a).abs()
            report['rows'][name]={'output':str(out.dtype),'components':a.numel(),'finite':bool(a.isfinite().all()),'mae':delta.mean().item(),'max':delta.max().item()}
        except Exception as e:
            report['rows'][name]={'error':str(e).split('backtrace')[0][:600]}
finally:
    ttnn.close_mesh_device(device)
dst=Path(__file__).with_name('results.json')
dst.write_text(json.dumps(report,indent=2))
print(dst,report)
