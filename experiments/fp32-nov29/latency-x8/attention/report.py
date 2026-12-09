"""Build an auditable paired ABBA comparison; all latency quantiles are recomputed from the individual samples."""
import copy
import csv
import hashlib
import json
import statistics
import zipfile
from pathlib import Path

import numpy as np

root=Path(__file__).resolve().parent
order=['A1-x8','B1-x1','B2-x1','A2-x8']
modes=['cpu_bf16','cpu_fp32','tt_resident','tt_host_roundtrip']

def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()

def dump(name, obj):
    (root/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def csv_write(name, rows):
    with (root/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def quantiles(ns):
    a=np.array(ns,dtype=np.float64)/1e6
    q25,q50,q75,q95=np.percentile(a,[25,50,75,95])
    return dict(samples=len(a),p50_ms=q50,p95_ms=q95,min_ms=a.min(),max_ms=a.max(),p25_ms=q25,p75_ms=q75)

trials={}; per_trial=[]; rows=[]; proofs=[]
for t in order:
    folder=root/t; proof=json.loads((folder/'proof.json').read_text()); assert proof['validated_complete']
    width=proof['expected_width']; assert t.endswith(f'x{width}') and sha(folder/'bench.py')==sha(root/'bench.py')==proof['benchmark_sha256']
    snapshots=proof['snapshots']; expected_node=f"/dev/tenstorrent/{proof['expected_minor']}"
    assert [p['phase'] for p in snapshots]==['before_open','after_open_before_benchmark','after_benchmark_before_close','after_close']
    assert all(p['pid']==proof['pid'] and all(p[k]['current_link_speed']=='32.0 GT/s PCIe' and int(p[k]['current_link_width'])==width for k in ('endpoint','upstream')) for p in snapshots)
    both=snapshots[1:3]
    assert all({f['target'] for f in p['open_kmd_fds']}=={expected_node} and {f['minor'] for f in p['open_kmd_fds']}=={proof['expected_minor']} for p in both)
    assert f"local chip ids/PCIe ids: {{0}}/[{proof['expected_minor']}]" in (folder/'bench.log').read_text()
    proofs.append(dict(trial=t,selector=proof['selector'],python_pid=proof['pid'],node=expected_node,endpoint=proof['expected_endpoint'],upstream=proof['expected_upstream'],speed='32.0 GT/s PCIe',negotiated_width=width,open_fds_before_after_measurement=[len(p['open_kmd_fds']) for p in both],endpoint_aiclk_mhz_before_after=[p['tt_sysfs']['tt_aiclk'] for p in both],start_utc=snapshots[0]['utc'],end_utc=snapshots[-1]['utc'],proof=f'{t}/proof.json'))
    doc=json.loads((folder/'measurements.json').read_text()); assert len(doc['rows'])==4 and doc['environment']['cpu_affinity']==[56,57,58,59]
    raw=list(csv.DictReader((folder/'samples.csv').open())); assert len(raw)==1216
    rows.extend(dict(trial=t,link_width=width,**r) for r in raw)
    for q in doc['rows']:
        for m in modes:
            timed=[int(v['duration_ns']) for v in raw if v['phase']=='sample' and int(v['sequence'])==q['sequence'] and v['mode']==m]
            warmup=[v for v in raw if v['phase']=='warmup' and int(v['sequence'])==q['sequence'] and v['mode']==m]
            assert len(timed)==64 and len(warmup)==12
            stats=quantiles(timed); assert all(np.isclose(value,q['modes'][m][k]) for k,value in stats.items())
            per_trial.append(dict(trial=t,link_width=width,sequence=q['sequence'],mode=m,**stats))
    trials[t]=doc
csv_write('samples.csv',rows);csv_write('per-trial.csv',per_trial);dump('link-proof.json',proofs)
pooled={}; comparison=[]
for width,pair in [(8,[order[0],order[3]]),(1,[order[1],order[2]])]:
    first=trials[pair[0]];combined=copy.deepcopy(first)
    combined['environment'].update(pcie_width=width,pcie_speed='32.0 GT/s PCIe',run_order=order,pooled_runs=pair,verified_endpoint=proofs[order.index(pair[0])]['endpoint'],verified_upstream=proofs[order.index(pair[0])]['upstream'],source='Unmodified previous TTNN 0.82 harness. Percentiles pooled from 64 timed reps x two chip-specific trials for each shape and mode. first_observed_ms is first observed in first trial; each individual trial retains separate first_observed_ms. hardware_load_start is the first trial initial snapshot.')
    for j,q in enumerate(combined['rows']):
        assert all(q['cpu_bf16_input_hash']==d['rows'][j]['cpu_bf16_input_hash'] for d in trials.values())
        for m in modes:
            stats=quantiles([int(x['duration_ns']) for x in rows if x['phase']=='sample' and x['mode']==m and x['trial'] in pair and int(x['sequence'])==q['sequence']]); assert stats['samples']==128
            ref=q['modes'][m]['correctness']
            q['modes'][m].update(stats)
            assert all(ref==d['rows'][j]['modes'][m]['correctness'] for d in trials.values())
        for m in ['tt_resident','tt_host_roundtrip']:
            q['ratio_cpu_bf16_over_warm_'+m]=q['modes']['cpu_bf16']['p50_ms']/q['modes'][m]['p50_ms']
    pooled[width]=combined
    dump('measurements.json' if width==8 else 'measurements-x1.json',combined)
for i,r in enumerate(pooled[8]['rows']):
    n=r['sequence']; rr=pooled[1]['rows'][i]; assert n==rr['sequence']; rec=dict(sequence=n,shape=r['shape'],qkv_bytes=r['qkv_bytes'],y_bytes=r['y_bytes'],input_sha256=r['cpu_bf16_input_hash'])
    for w in (8,1):
        d=pooled[w]['rows'][i]['modes']
        for m in modes:
            for k in ('p50_ms','p95_ms'):rec[f'x{w}_{m}_{k}']=d[m][k]
    for m in modes:
        rec[f'x1_over_x8_{m}_p50']=rec[f'x1_{m}_p50_ms']/rec[f'x8_{m}_p50_ms']
    rec.update({'tt_vs_cpu_fp32math_'+k:v for k,v in r['modes']['tt_resident']['correctness'].items()});comparison.append(rec)
prior=json.loads((root/'prior-cpu32/cpu-scaling-32.json').read_text())
for old in prior['rows']:
    new=next(v for v in comparison if v['sequence']==old['sequence']);assert new['input_sha256']==old['bf16_input_hash']
    for w in (1,8):
        for m in ['tt_resident','tt_host_roundtrip']:
            old[f'cpu32_p50_over_x{w}_{m}']=old['p50_ms']/new[f'x{w}_{m}_p50_ms']
prior['provenance']='Previously measured with the exact same BF16 Q/K/V on this host. one thread per CPU physical core 0-31, 12 warmup and 64 timed samples; CPU trial was earlier than this ABBA test.'
dump('prior-cpu32-comparison.json',prior)
summary=dict(title='Matched Gen5 x8 vs x1, Blackhole causal BF16 SDPA',measured_at='2026-11-29 UTC',runs=order,details='ABBA serialized on CPU 56-59; same 4T CPU. Identical benchmark SHA256, TTNN 0.82.0 SFPI 7.93.0 and matched frozen input bytes. 12 warmup and 64 timed samples per trial, shape and mode. Pooled 128 samples per arm. Synchronized wall clock. A and B are different Blackhole ASIC IDs on the same galaxy-blackhole board serial, attached through different PCIe links on the same NUMA node (hardware-identity.json). No lane-width retraining or toggling on a single card. Per-trial rows make time variation visible. Inference forward only. No weights or Q/K/V projections in SDPA.',raw_total_rows=len(rows),timed_rows=sum(v['phase']=='sample' for v in rows),link_proofs=proofs,rows=comparison,prior_cpu32=prior['rows'],raw='samples.csv',x8='measurements.json',x1='measurements-x1.json',per_trial='per-trial.csv',bench_source='bench.py',sha256=sha(root/'bench.py'))
dump('summary.json',summary);csv_write('comparison.csv',[dict(r,shape='x'.join(map(str,r['shape']))) for r in comparison]); print(json.dumps(comparison,indent=2))
