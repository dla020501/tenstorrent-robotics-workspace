"""CPU-only matched-input flash SDPA control across one thread per physical core."""
import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

root = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument('--threads', type=int, required=True)
args=p.parse_args()
torch.set_num_interop_threads(1)
torch.set_num_threads(args.threads)
cpus=sorted(os.sched_getaffinity(0))
assert cpus==list(range(args.threads))
rows=[]
samples=[]
with torch.inference_mode():
    for length in (64,2048):
        gen=torch.Generator().manual_seed(44211+length)
        qkv=tuple(torch.randn(1,8,length,64,generator=gen).bfloat16().contiguous() for _ in range(3))
        h=hashlib.sha256()
        for x in qkv:
            h.update(x.view(torch.int16).numpy().tobytes())
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            y=F.scaled_dot_product_attention(*qkv, is_causal=True, dropout_p=0.0)
        dispatch=[e.key for e in prof.key_averages() if 'scaled_dot' in e.key]
        assert 'aten::_scaled_dot_product_flash_attention_for_cpu' in dispatch
        for phase,count in [('warmup',12),('sample',64)]:
            raw=[]
            for i in range(count):
                start=time.perf_counter_ns()
                result=F.scaled_dot_product_attention(*qkv, is_causal=True, dropout_p=0.0)
                ns=time.perf_counter_ns()-start
                raw.append(ns)
                del result
                samples.append(dict(sequence=length,threads=args.threads,phase=phase,iteration=i,duration_ns=ns))
        p50,p95=np.percentile(np.asarray(raw)/1e6,[50,95])
        rows.append(dict(sequence=length,threads=args.threads,shape=list(qkv[0].shape),bf16_input_hash=h.hexdigest(),output_dtype=str(y.dtype),dispatch=dispatch,warmups=12,samples=64,p50_ms=p50,p95_ms=p95))
summary=dict(rows=rows,load_average_at_end=os.getloadavg(),cpus=cpus,torch=torch.__version__,intraop=torch.get_num_threads(),interop=torch.get_num_interop_threads(),omp_proc_bind=os.environ.get('OMP_PROC_BIND'),omp_places=os.environ.get('OMP_PLACES'))
(root/f'cpu-scaling-{args.threads}.json').write_text(json.dumps(summary,indent=2)+'\n')
with (root/f'cpu-scaling-{args.threads}.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(samples[0]));w.writeheader();w.writerows(samples)
