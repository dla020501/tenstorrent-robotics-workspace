"""Measure checkpoint lookup via the native BF16 control and a device FP32 gather replacement."""
import hashlib
import json
from pathlib import Path
import torch
import ttnn
from safetensors import safe_open
from fp32_head_ops import metric
root=Path(__file__).resolve().parent
ref=json.loads((root/'cpu_fp32.json').read_text())
base=Path(ref['checkpoint']);key='language_model.model.embed_tokens.weight'
shard=json.loads((base/'model.safetensors.index.json').read_text())['weight_map'][key]
with safe_open(base/shard,framework='pt',device='cpu') as f:w=f.get_tensor(key)
ids=torch.tensor(json.loads((root/'head_device.json').read_text())['native_embedding']['input_ids'])
assert hashlib.sha256(ids.view(torch.uint8).numpy().tobytes()).hexdigest()==ref['ids_sha256']
expected=w[ids[0]].float()
torch.set_num_threads(4)
device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),physical_device_ids=[0])
result={'table':list(w.shape),'prompt_ids':ids.numel(),'checkpoint_storage':str(w.dtype)}
try:
    ti=ttnn.from_torch(ids.int(),dtype=ttnn.uint32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
    def transfer(x,dtype):return ttnn.from_torch(x.contiguous(),dtype=dtype,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
    wb=transfer(w,ttnn.bfloat16)
    try:
        mixed=ttnn.to_torch(ttnn.embedding(ti,wb,layout=ttnn.TILE_LAYOUT)).reshape(expected.shape).float()
        result['native_bf16_vs_cpu']=metric(mixed,expected)
    except Exception as e:result['native_bf16_error']=str(e).split('backtrace:')[0][:500]
    wf=transfer(w.float(),ttnn.float32)
    try:
        ix=transfer(ids[0,:,None].expand(-1,w.shape[1]).int(),ttnn.uint32)
        out=ttnn.gather(wf,0,ix)
        actual=ttnn.to_torch(out)
        result['fp32_gather_vs_cpu']=metric(actual,expected)
    except Exception as e:result['fp32_gather_error']=str(e).split('backtrace:')[0][:700]
    if 'fp32_gather_vs_cpu' not in result:
        rows=[ttnn.slice(wf,[i,0],[i+1,w.shape[1]],[1,1]) for i in ids[0].tolist()]
        actual=ttnn.to_torch(ttnn.concat(rows,dim=0))
        result['fp32_host_selected_device_slice_and_concat_vs_cpu']=metric(actual,expected)
finally:
    ttnn.close_mesh_device(device)
    (root/'embedding_fallback.json').write_text(json.dumps(result,indent=2))
