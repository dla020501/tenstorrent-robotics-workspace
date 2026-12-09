import csv,json,math,statistics,zipfile
from pathlib import Path
p=Path(__file__).resolve().parent
runs={f:json.loads((p/(f+'.json')).read_text()) for f in ('torch_xla','ttnn082')}
assert runs['torch_xla']['fixture']==runs['ttnn082']['fixture']
rows=[]
for env,r in runs.items():
 for case,d in r['cases'].items():
    samples=d['latency_ns']
    assert len(samples)==r['n']==200
    assert d['thread_affinity'].keys()=={'48-51'} and d['affinity_after_timing']==[48,49,50,51]
    assert statistics.median(samples)/1e6==d['latency_ms_p50'] and sorted(samples)[math.ceil(.95*200)-1]/1e6==d['latency_ms_p95']
    if case.startswith('xla_'):
        assert d['executed_fallback_counts'].get('aten::grid_sampler_2d')==r['n']
        if d['flags']['grad_input_and_grid']:assert d['executed_fallback_counts'].get('aten::grid_sampler_2d_backward')==r['n']
    cpu=('cpu_forward_native_runtime' if env=='ttnn082' else 'cpu_forward_backward' if d['flags']['grad_input_and_grid'] else 'cpu_forward')
    error=d['output_or_grad_errors'][0]
    rows.append(dict(runtime=env,torch=r['torch'],case=case,**d['flags'],warmup=r['warmup'],n=len(samples),p50_ms=d['latency_ms_p50'],p95_ms=d['latency_ms_p95'],
                     cpu_comparator=cpu,p50_ratio_to_cpu=d['latency_ms_p50']/r['cases'][cpu]['latency_ms_p50'],output_elements=error['elements'],output_mae=error['mae'],output_max_abs=error['max_abs'],
                     fallback_counter_instrumented=case.startswith('xla_'),fallback_forward_count=d['executed_fallback_counts'].get('aten::grid_sampler_2d') if case.startswith('xla_') else None,
                     fallback_backward_count=d['executed_fallback_counts'].get('aten::grid_sampler_2d_backward',0) if case.startswith('xla_') else None,
                     native_device_log=('native/generated/watcher/kernel_names.txt' if case.startswith('ttnn_') else None)))
assert len(rows)==9
report=dict(cases=rows,fixture=runs['torch_xla']['fixture'],unit='milliseconds per individual invocation, warmed, batch=1, host wall clock perf_counter_ns, synchronized',
 scope='Single bilinear 2D grid-sampling operation with a prebuilt DreamVLA-style shift. Excludes image loading, random drawing, preparing the spatial padding/grid, model, optimizer, full training, rollouts. Native resident uses already NHWC C=32-padded device tensors, and its host-roundtrip includes formatting and crop. XLA resident may transfer internally during fallback. CPU is single-thread, using the corresponding Torch runtime for each ratio. Native TTNN backward not benchmarked.',
 percentile='P50 median of 200 observations including averaging the two center values. P95 nearest-rank sorted index ceil(.95*n)-1.',
 sources={'dream_augmentation':'https://github.com/Zhangwenyao1/DreamVLA/blob/2318020723b774f928bd328d807bae8f14b3b9f4/utils/data_utils.py#L326-L354','ttnn_grid_source':'https://github.com/tenstorrent/tt-metal/blob/v0.82.0/ttnn/cpp/ttnn/operations/pool/grid_sample/device/grid_sample_device_operation.cpp','tt_device_skill':'https://github.com/tenstorrent/skills/blob/fb21b800c5b4aa6351efd9110b7bc3d4eaae74f3/plugins/tt-model-bringup/skills/tt-device-usage/SKILL.md','xla_fallback':'https://github.com/pytorch/xla/blob/56f8e61f32e1218b167ab08ab4015e2baaadf3b1/torch_xla/csrc/aten_fallback.cpp#L425-L461'})
(p/'results.json').write_text(json.dumps(report,indent=2))
with (p/'grid-latency.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=tuple(rows[0]));w.writeheader();w.writerows(rows)
files=['pcie_proof.py','pcie-torch_xla.jsonl','pcie-ttnn082.jsonl','hardware-proof.json','results.json','measure.py','run.sh','summarize.py','grid-latency.csv','torch_xla.json','ttnn082.json','forge/run.log','native/run.log','native/generated/watcher/kernel_names.txt']
with zipfile.ZipFile(p/'grid-latency-evidence.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
 for s in files:z.write(p/s,s)
with zipfile.ZipFile(p/'grid-latency-evidence.zip') as z:assert z.testzip() is None
for r in rows:print(r['case'],round(r['p50_ratio_to_cpu'],2))
