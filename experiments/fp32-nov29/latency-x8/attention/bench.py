"""Matched causal SDPA latency using real Blackhole and four pinned CPU threads; collect wall latency separately from on-chip profiling."""
import argparse,csv,gc,hashlib,importlib.metadata,json,os,platform,random,subprocess,time
from pathlib import Path
import numpy as np
import torch,ttnn
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
root=Path(__file__).resolve().parent
def torch_att(inputs):
    return F.scaled_dot_product_attention(*inputs,attn_mask=None,dropout_p=0.0,is_causal=True)
def tt_att(inputs):
    return ttnn.transformer.scaled_dot_product_attention(*inputs,is_causal=True)
def put(xs,device):
    return tuple(ttnn.from_torch(x,dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device,memory_config=ttnn.DRAM_MEMORY_CONFIG) for x in xs)
def data(n):
    gen=torch.Generator().manual_seed(44211+n)
    return tuple(torch.randn(1,8,n,64,generator=gen).to(torch.bfloat16).contiguous() for _ in range(3))
def digest(xs):
    h=hashlib.sha256()
    for x in xs:h.update(x.contiguous().view(torch.int16).numpy().tobytes())
    return h.hexdigest()
def error(ref,value):
    diff=(value.detach().float()-ref.detach().float()).reshape(-1)
    return dict(n=diff.numel(),mae=diff.abs().mean().item(),rmse=diff.square().mean().sqrt().item(),max_abs=diff.abs().max().item(),nonfinite=int((~diff.isfinite()).sum()),pcc=torch.corrcoef(torch.stack([ref.flatten(),value.float().flatten()]))[0,1].item())
def clock(name,fn,dev):
    if name.startswith('tt_'):ttnn.synchronize_device(dev)
    t=time.perf_counter_ns();out=fn()
    if name.startswith('tt_'):ttnn.synchronize_device(dev)
    elapsed=time.perf_counter_ns()-t
    return elapsed,out
def stats(vals):
    a=np.array(vals,dtype=np.float64)/1e6
    return dict(samples=len(vals),p50_ms=float(np.percentile(a,50)),p95_ms=float(np.percentile(a,95)),min_ms=float(a.min()),max_ms=float(a.max()),p25_ms=float(np.percentile(a,25)),p75_ms=float(np.percentile(a,75)))
@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--profile',action='store_true');parser.add_argument('--lengths',type=int,nargs='+',default=[64,256,1024,2048]);args=parser.parse_args()
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    assert torch.get_num_threads()==4
    sysinfo=dict(cpu=next(z.split(':',1)[1].strip() for z in Path('/proc/cpuinfo').read_text().splitlines() if z.startswith('model name')),cpu_affinity=sorted(os.sched_getaffinity(0)),num_threads=torch.get_num_threads(),interop=torch.get_num_interop_threads(),cpu_capability=torch.backends.cpu.get_cpu_capability(),torch=torch.__version__,ttnn=importlib.metadata.version('ttnn'),kernel=platform.release(),chip=os.environ['TT_VISIBLE_DEVICES'],sfpi='7.93.0',timer='perf_counter_ns; TT device synchronized immediately before (outside timer) and after (inside timer) every call in warmup, cold and measurement; CPU calls synchronous',backend_config='TTNN fused SDPA v0.82 default program_config and compute_kernel_config, BF16 tiled QKV/outputs in DRAM; causal no dropout, no attention parameters; no QKV or output projections.',cpu_config='PyTorch CPU SDPA default dispatcher, frozen quantized BF16 QKV inputs and separately cast FP32 inputs; math backend in FP32 only for scoring.',hardware_load_start=os.getloadavg())
    dev=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),physical_device_ids=[0])
    out=dict(environment=sysinfo,rows=[],input_counts={})
    sample_rows=[];gen=random.Random(816)
    try:
        for n in args.lengths:
            x=data(n);x32=tuple(v.float() for v in x);xt=put(x,dev);ttnn.synchronize_device(dev)
            if args.profile:
                for _ in range(5):_,v=clock('tt_resident',lambda:tt_att(xt),dev);del v
                ttnn.ReadDeviceProfiler(dev);continue
            # Materialize all references outside any timed region.
            with sdpa_kernel([SDPBackend.MATH]):ref=torch_att(x32)
            def roundtrip():
                placed=put(x,dev)
                return ttnn.to_torch(tt_att(placed))
            funcs=dict(cpu_bf16=lambda:torch_att(x),cpu_fp32=lambda:torch_att(x32),tt_resident=lambda:tt_att(xt),tt_host_roundtrip=roundtrip)
            rec=dict(sequence=n,shape=list(x[0].shape),cpu_bf16_input_hash=digest(x),qkv_bytes=sum(s.numel()*2 for s in x),y_bytes=x[0].numel()*2,modes={})
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as p:
                torch_att(x);torch_att(x32)
            rec['cpu_dispatch']=[e.key for e in p.key_averages() if 'scaled_dot' in e.key]
            for mode,fn in funcs.items():
                duration,o=clock(mode,fn,dev)
                rec['modes'][mode]=dict(first_observed_ms=duration/1e6,correctness=error(ref,ttnn.to_torch(o) if mode=='tt_resident' else o))
                del o
            # One randomized serial block of all four modes per repetition limits drift.
            for phase,reps in [('warmup',12),('sample',64)]:
                for rep in range(reps):
                    order=list(funcs);gen.shuffle(order)
                    for position,mode in enumerate(order):
                        dt,o=clock(mode,funcs[mode],dev);del o
                        sample_rows.append(dict(sequence=n,phase=phase,iteration=rep,position=position,mode=mode,duration_ns=dt))
            for mode in funcs:
                v=[q['duration_ns'] for q in sample_rows if q['sequence']==n and q['phase']=='sample' and q['mode']==mode]
                rec['modes'][mode].update(stats(v))
            rec['ratio_cpu_bf16_over_warm_tt_resident']=rec['modes']['cpu_bf16']['p50_ms']/rec['modes']['tt_resident']['p50_ms']
            rec['ratio_cpu_bf16_over_warm_tt_host_roundtrip']=rec['modes']['cpu_bf16']['p50_ms']/rec['modes']['tt_host_roundtrip']['p50_ms']
            out['rows'].append(rec)
            (root/'measurements.json').write_text(json.dumps(out,indent=2,allow_nan=False))
            with (root/'samples.csv').open('w') as f:
                w=csv.DictWriter(f,fieldnames=list(sample_rows[0]));w.writeheader();w.writerows(sample_rows)
            print(n,{k:(v['p50_ms'],v['p95_ms']) for k,v in rec['modes'].items()},flush=True)
    finally:
        ttnn.close_mesh_device(dev)
if __name__=='__main__':main()
