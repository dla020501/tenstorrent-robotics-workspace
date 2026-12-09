"""Verify paired measurements, quantify hardware-zone spans, and export website tables."""
import csv
import hashlib
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent

def write_json(name, data):
    (root/name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')

def write_csv(name, rows):
    with (root/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def check_timings(records, row, mode=None):
    subset=[s for s in records if int(s['sequence'])==row['sequence'] and (mode is None or s['mode']==mode)]
    assert len(subset)==76
    vals=[int(s['duration_ns']) for s in subset if s['phase']=='sample']
    assert len(vals)==64
    p50,p95=np.percentile(np.array(vals)/1e6,[50,95]); measured=row['modes'][mode] if mode else row
    assert np.isclose(measured['p50_ms'],p50,rtol=1e-12) and np.isclose(measured['p95_ms'],p95,rtol=1e-12)

original=json.loads((root/'measurements.json').read_text())
raw=list(csv.DictReader((root/'samples.csv').open()))
dispatch=json.loads((root/'cpu-dispatch.json').read_text())
assert len(raw)==1216 and len(dispatch['rows'])==8
flat=[]
zone_runs=[]
zone_medians=[]
for row in original['rows']:
    n=row['sequence']
    out={'sequence':n,'shape':'x'.join(map(str,row['shape']))}
    for mode,stat in row['modes'].items():
        check_timings(raw,row,mode)
        out.update({mode+'_'+k:stat[k] for k in ('p50_ms','p95_ms')})
    for rec in (rec for rec in dispatch['rows'] if rec['sequence']==n):
        assert rec['bf16_source_sha256']==row['cpu_bf16_input_hash'] and 'aten::_scaled_dot_product_flash_attention_for_cpu' in rec['ops']
    for m in ('tt_resident','tt_host_roundtrip'):
        out['ratio_cpu4_bf16_over_'+m]=row['modes']['cpu_bf16']['p50_ms']/row['modes'][m]['p50_ms']
    out.update({'tt_'+k:v for k,v in row['modes']['tt_resident']['correctness'].items()})
    assert row['modes']['tt_resident']['correctness']==row['modes']['tt_host_roundtrip']['correctness']
    flat.append(out)
    source=f'bundle-profiles/S{n}/.logs/profile_log_device.csv'
    grouped=defaultdict(dict)
    with (root/source).open() as f:
        freq=int(re.search(r'CHIP_FREQ\[MHz\]:\s*(\d+)',next(f))[1]); allrows=0
        for d in csv.DictReader(f,skipinitialspace=True):
            allrows+=1
            if not d['zone name'].strip().endswith('-KERNEL'):continue
            key=tuple(d[col].strip() for col in ('PCIe slot','core_x','core_y','RISC processor type','timer_id','zone name'))
            spans=grouped[int(d['run host ID'])].setdefault(key,{})
            assert d['type'] not in spans
            spans[d['type']]=int(d['time[cycles since reset]'])
    assert len(grouped)==5 and allrows==12000
    ordered=sorted(grouped)
    for i,rid in enumerate(ordered):
        ks=grouped[rid]
        assert all(set(x)=={'ZONE_START','ZONE_END'} and x['ZONE_END']>=x['ZONE_START'] for x in ks.values())
        lens=[p['ZONE_END']-p['ZONE_START'] for p in ks.values()]
        cycles=max(q['ZONE_END'] for q in ks.values())-min(q['ZONE_START'] for q in ks.values())
        zone_runs.append(dict(sequence=n,index=i,run_host_id=rid,clock_mhz=freq,unique_cores=len({k[1:3] for k in ks}),kernel_risc_pairs=len(ks),device_span_cycles=cycles,device_span_us=cycles/freq,longest_matched_risc_us=max(lens)/freq,median_matched_risc_us=statistics.median(lens)/freq,raw_csv=source))
    warm=[s for s in zone_runs if s['sequence']==n and s['index']>0]
    zone_medians.append(dict(sequence=n,first_observed_included=False,launches=len(warm),median_onchip_span_us=statistics.median(s['device_span_us'] for s in warm),range_us=[min(s['device_span_us'] for s in warm),max(s['device_span_us'] for s in warm)],matched_risc_pairs_per_launch=warm[0]['kernel_risc_pairs'],cores_per_launch=warm[0]['unique_cores'],csv=source))
write_csv('timing-table.csv',flat)
write_csv('device-zones.csv',zone_runs)
scaling=[]
for threads in (8,16,32):
    doc=json.loads((root/f'cpu-scaling-{threads}.json').read_text())
    calls=list(csv.DictReader((root/f'cpu-scaling-{threads}.csv').open()))
    assert doc['cpus']==list(range(threads)) and doc['intraop']==threads
    for item in doc['rows']:
        check_timings(calls,item)
        n=item['sequence']; row=next(r for r in original['rows'] if r['sequence']==n)
        assert row['cpu_bf16_input_hash']==item['bf16_input_hash']
        ratios={m:item['p50_ms']/row['modes'][m]['p50_ms'] for m in ['tt_resident','tt_host_roundtrip']}
        scaling.append(dict(**item,ratio_cpu_bf16_over_tt_resident=ratios['tt_resident'],ratio_cpu_bf16_over_tt_host_roundtrip=ratios['tt_host_roundtrip']))
write_json('cpu-scaling.json',dict(description='CPU default BF16 flash SDPA, 1 logical thread per distinct physical core, 0 through N-1. Each trial serialized with /tmp/tt-latency-fullcpu.lock. Independent of original 4-thread GPU-free host measurements. Ratios use medians from these CPU runs divided by TTNN v0.82 synced medians measured in the original four-thread host setup.',samples_per_case=64,consecutive_warmup=12,rows=scaling))
write_json('summary.json',dict(date='2026-11-29',name='Native BF16 causal scaled dot-product attention latency',environment=original['environment'],method='Single Blackhole, B=1,H=8,D=64. BF16 causal self-attention forward, dropout 0, no parametrized projections. CPU inputs and CPU outputs host. Resident variant takes on-device tiled Q/K/V and leaves output in DRAM. Roundtrip prepares fixed host BF16 Q/K/V, transfers each, executes, returns a BF16 CPU output. CPU BF16/FP32 use CPU Flash SDPA as directly observed separately by dtype. All error metrics evaluated in FP32 against PyTorch CPU SDPA forced to the math backend with the same quantized input values.',runs=dict(lengths=[64,256,1024,2048],samples_per_condition=64,warmups_per_condition=12,measured_total=1024,warmup_total=192,raw='samples.csv',phase_order='Interleaved, randomized serial blocks after a separate first observation per mode, length. Warm kernel compilation and setup excluded from p50/p95. Independent CPU thread scaling in cpu-scaling.json.'),rows=flat,cpu_scaling='cpu-scaling.json',cpu32=[r for r in scaling if r['threads']==32],device_profiler=dict(primary_wheel='v0.82.0',primary_result='Stock wheel rejected TT_METAL_DEVICE_PROFILER because it requires a Tracy-enabled build. Real-time callback captured zero timestamps for all four shapes, zero reported drops. Primary values are synchronized wall times; device-only cycles unavailable on this wheel here.',separate_build='changh95 VLA-JEPA Metalium commit 44d66500520; imported TTNN source metadata 0.75.0rc10.dev2726+g44d66500520, bundled site-packages metadata 0.65.2.dev11169+g44d66500520',auxiliary='Same BF16 shapes and RNG; profiler on. One on-chip latency interval per explicit synchronized launch from earliest kernel-zone start to latest end for that run. Each processor/zone start and end pair validated. Header clock read separately from each file. Four warmed intervals give a descriptive median and range; this separate build is excluded from primary wall latency comparisons.',rows=zone_medians),scope='Operator forward latency, one chip, one CPU. No model-level layers, optimizer, training, scheduling spike analysis, KV cache/decode or simulator included. Speedups reported as a measured CPU median divided by corresponding TT median.',replay='README.md',source_links={'ttnn_release':'https://github.com/tenstorrent/tt-metal/releases/tag/v0.82.0','native_sdpa':'https://github.com/tenstorrent/tt-metal/blob/bfc3f70fd49af2cbdc7d8263ad288daaf6eed049/ttnn/cpp/ttnn/operations/transformer/sdpa/sdpa.cpp','skill':'https://github.com/tenstorrent/skills/blob/fb21b800c5b4aa6351efd9110b7bc3d4eaae74f3/plugins/tt-debug-tools/skills/tt-profiler/SKILL.md'}))
print('On-chip supplemental kernel envelopes, microseconds:',[(s['sequence'],round(s['median_onchip_span_us'],2)) for s in zone_medians])
print('CPU32 speedup, resident + host:',[(r['sequence'],r['ratio_cpu_bf16_over_tt_resident'],r['ratio_cpu_bf16_over_tt_host_roundtrip']) for r in scaling if r['threads']==32])
