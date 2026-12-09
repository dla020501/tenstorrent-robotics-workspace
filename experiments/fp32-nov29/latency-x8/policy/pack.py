"""Build replayable evidence; calculate CPU-vs-TT action deltas independently of rollout archives."""
import csv
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np
from gen5 import finalize

root=Path(__file__).resolve().parent
def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def compare(a,b):
    d=np.abs(a-b)
    return dict(mae_fp32=float((d * (np.float32(1.)/np.float32(d.size))).sum(dtype=np.float32)),
                max_abs_fp32=float(d.max()),bitwise_equal=bool(np.array_equal(a,b)),
                component_count=int(d.size),unique_action_pairs=int(np.unique(a.reshape(-1,2),axis=0).shape[0]))
def archive(name,files):
    with zipfile.ZipFile(root/name,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(set(files)):z.write(p,p.relative_to(root))
    with zipfile.ZipFile(root/name) as z:assert z.testzip() is None
def main():
    grouped=[]
    for mode in ('native','native_no_const_eval','dot_primitive','vector'):
        cpu_mode=mode
        for b in (1,4):
            cpu_tag=f'{cpu_mode}_cpu_b{b}'
            tt_tag=f'{mode}_tt_b{b}'
            c=read(root/'logs'/(cpu_tag+'.json'));t=read(root/'logs'/(tt_tag+'.json'))
            assert c['obs_sha256']==t['obs_sha256'] and c['n']==t['n']==160
            for r in (c,t):
                csvpath=root/'logs'/(r['tag']+'.csv')
                with csvpath.open() as h: raw=[int(x['elapsed_ns']) for x in csv.DictReader(h)]
                assert len(raw)==r['n'] and abs(np.median(raw)*1e-6-r['median_ms'])<1e-10
                assert r['torch_intra']==r['torch_inter']==1 and r['affinity']==[40,41,42,43]
            a=np.load(root/'logs'/(tt_tag+'.npy')); ref=np.load(root/'logs'/(cpu_tag+'.npy'))
            grouped.append(dict(mode=mode,batch=b,measured_calls=t['n'],cpu_p50_ms=c['median_ms'],cpu_p95_ms=c['p95_ms'],
                tt_p50_ms=t['median_ms'],tt_p95_ms=t['p95_ms'],tt_first_call_ms=t['first_call_ms'],tt_to_cpu_latency_ratio_p50=t['median_ms']/c['median_ms'],
                tt_vs_matched_cpu=compare(a,ref),tt_vs_archived_actions=t['archive_parity'],tt_counters=t['metrics_sample_counts'],
                tt_reported_compile_count=t['metrics_sample_counts'].get('CompileTime',0),tt_aten_fallbacks=t['fallbacks'],tt_graph=t['hlo'],
                obs_sha256=t['obs_sha256'],raw_cpu='logs/'+cpu_tag+'.csv',raw_tt='logs/'+tt_tag+'.csv'))
    j=dict(scope='Deterministic 2D upper-policy mean only, using resident weights and real recorded host observations. Simulated rollout replay; the latency interval excludes physics, lower policies, server IPC and rendering.',
        trained_checkpoint=read(root/'data/provenance.json'),device='Blackhole physical selector 13, process FD /dev/tenstorrent/13, verified PCIe Gen5 ×8 on endpoint and parent (TT-XLA PJRT 1.4.0).',
        cpu='AMD EPYC 9354P. Torch intra/inter threads 1/1 for both clients. OMP, MKL, OpenBLAS 1. Affinity logical CPUs 40–43. Other users/workloads may share host.',
        actor='26 observation to 64 hidden, ReLU and LayerNorm, 64 hidden and LayerNorm, 2 means. 6274 weights/bias/scales used; the two learned Gaussian log-standard deviations are not required for deterministic means.',
        scope_per_call='Single-flight wall time starts with a host NumPy view, includes torch.from_numpy and input upload, forward, torch_xla.sync(wait=True) and host action download; stops when a NumPy action is available. No simulated state step. Each case in its own process on the same host. All 17 warmup calls excluded; 160 chronological calls per case, 80 per PhysX seed. Batch1 is scene slot 1; batch4 is the four synchronized original environment slots.',
        quantiles='Raw perf_counter_ns; linear percentile; milliseconds. First call includes per-process setup/compile, with disk cache shared across runs, and is not cold hardware boot latency.',
        arithmetic='Float32 input/weights/output. Native dot path may use reduced input precision. Vector path uses explicit pairwise FP32 multiply/add (zero graph dot and generic reduce). Errors use FP32 host arithmetic; multiply by reciprocal length before summing absolute differences to avoid overflow on the raw native faulty path.',
        modes={'native':'Native F.linear and F.layer_norm, same PyTorch expression on CPU and TT.',
               'native_no_const_eval':'Same native graph as native with TT compile option enable_const_eval=false. The same native CPU expression was measured again in this row.',
               'dot_primitive':'Native matrix products with explicit centered-mean/variance LayerNorm.',
               'vector':'Same pairwise vector FP32 inference as archived Tensor / PhysX control.'},
        mean_output_checkpoint_verified_against_archived_rollout=True,rows=grouped,
        runtime={'torch':'2.11.0+cpu','torch_xla':'2.9.0+git56f8e61','pjrt_tt':'1.4.0','pjrt_sha':'941a6b866a9284cadd4b33e3c4b0dc973b3e8ba5','mlir_sha':'6b2d83bbee7bc60e8521b814368d32785df6cd73','metal_sha':'f1f4ff75579ebd7a69c7da52d45368f273026d85'},
        sources={'MAPush':'https://github.com/collaborative-mapush/MAPush/tree/0e61e1bac03ed42300b48bb988d4a5b87cdee13b','skills':'https://github.com/tenstorrent/skills/tree/fb21b800c5b4aa6351efd9110b7bc3d4eaae74f3'})
    finalize(j)
    (root/'policy-latency.json').write_text(json.dumps(j,indent=2,allow_nan=False)+'\n')
    code=[root/n for n in ['README.md','policy_latency.py','vector_ops.py','prepare.py','pack.py','gen5.py','link_proof.py','run.sh','suite.sh']]
    archive('policy-latency-code.zip',code)
    archive('policy-latency-compact.zip',[*code,root/'policy-latency.json',root/'data/provenance.json',*list((root/'logs').glob('*.csv')),*list((root/'logs').glob('*.log')),*list((root/'link').glob('*')),*list((root/'ir').glob('*.mlir'))])
    archive('policy-latency-replay.zip',[*code,root/'policy-latency.json',*list((root/'data').glob('*')),*list((root/'ir').glob('*.mlir')),*list((root/'logs').glob('*')),*list((root/'link').glob('*')),*list((root/'previous').glob('*.json'))])
    print('mode b CPU p50/p95 TT p50/p95 TT / CPU parity max-abs TT / real max-abs')
    for r in grouped:
        print(r['mode'],r['batch'],*[round(r[k],4) for k in ['cpu_p50_ms','cpu_p95_ms','tt_p50_ms','tt_p95_ms']],r['tt_vs_matched_cpu']['max_abs_fp32'],r['tt_vs_archived_actions']['max_abs'])
if __name__=='__main__':main()
