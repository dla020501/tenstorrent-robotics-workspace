import hashlib
import json
import os
from pathlib import Path

import torch
from torch.nn import functional as F

root = Path(__file__).resolve().parent
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
rows = []
with torch.inference_mode():
    for n in (64, 256, 1024, 2048):
        gen = torch.Generator().manual_seed(44211+n)
        values = tuple(torch.randn(1, 8, n, 64, generator=gen).bfloat16().contiguous() for _ in range(3))
        h = hashlib.sha256()
        for x in values:
            h.update(x.view(torch.int16).numpy().tobytes())
        for dtype in (torch.bfloat16, torch.float32):
            tensors = tuple(x.to(dtype) for x in values)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as p:
                y = F.scaled_dot_product_attention(*tensors, is_causal=True, dropout_p=0.0)
            keys = [ev.key for ev in p.key_averages() if 'scaled_dot' in ev.key]
            rows.append(dict(sequence=n, dtype=str(dtype), output_dtype=str(y.dtype), bf16_source_sha256=h.hexdigest(), ops=keys))
out=dict(torch=torch.__version__,cpu_affinity=sorted(os.sched_getaffinity(0)),intraop=torch.get_num_threads(),interop=torch.get_num_interop_threads(),cpu_capability=torch.backends.cpu.get_cpu_capability(),rows=rows)
(root/'cpu-dispatch.json').write_text(json.dumps(out, indent=2)+'\n')
