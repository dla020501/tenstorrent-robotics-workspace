"""Evaluate the complete 32,064-way LM head on every greedy FP32 CPU prefix, using 256-row blocks."""
import json
import statistics
import time
from pathlib import Path
import torch
import ttnn
from safetensors import safe_open
from fp32_head_ops import matrix, metric, vector

root=Path(__file__).resolve().parent
base=Path(json.loads((root/'cpu_fp32.json').read_text())['checkpoint'])
data=torch.load(root/'head_inputs.pt',weights_only=True)
hidden=data['hidden']
reference=data['reference_full_logits']
torch.set_num_threads(4)
key='language_model.lm_head.weight'
shard=json.loads((base/'model.safetensors.index.json').read_text())['weight_map'][key]
with safe_open(base/shard,framework='pt',device='cpu') as f:
    weights=f.get_tensor(key).float()
assert reference.shape==(7,32064) and weights.shape==(32064,4096)
assert torch.equal(weights[31744:32000],data['action_rows'])
device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),physical_device_ids=[0])
result={'geometry':[7,4096,32064],'vector_block_output_rows':256,
        'scope':'Seven float32 CPU prefixes; full vocabulary logits, with the LM head running on one physical device',
        'timing_scope':'Wall time includes uploads, readback and synchronization, after one warm-up. Repeated head subset reuses the compiled program. Full vector 126 blocks, full matrix 1 op.'}
try:
    for name,op in [('matrix',matrix),('vector_tree',vector)]:
        for _ in range(1):op(hidden,weights[31744:32000],device)
        times=[]
        for _ in range(6):
            start=time.perf_counter()
            op(hidden,weights[31744:32000],device)
            ttnn.synchronize_device(device)
            times.append(time.perf_counter()-start)
        begin=time.perf_counter()
        if name=='vector_tree':
            full=torch.cat([op(hidden,block,device) for block in weights.split(256)],dim=1)
        else:
            full=op(hidden,weights,device)
        ttnn.synchronize_device(device)
        seconds=time.perf_counter()-begin
        result[name]=dict(seconds_full_vocab=seconds,subset_6_durations_s=times,subset_time_median_s=statistics.median(times),
            full_logits=metric(full,reference),action_rows=metric(full[:,31744:32000],reference[:,31744:32000]),
            full_argmax_ids=full.argmax(-1).tolist(),full_argmax_matches=int((full.argmax(-1)==reference.argmax(-1)).sum()),
            positions=7)
        (root/'vocab_device.json').write_text(json.dumps(result,indent=2))
finally:
    ttnn.close_mesh_device(device)
