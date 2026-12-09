from pathlib import Path
import csv,json,zipfile
p=Path(__file__).resolve().parent
r=json.loads((p/'results.json').read_text())
rows=[]
cpu=r['cases']['cpu_native_autograd']['p50_ms']
pair=r['cases']['cpu_matched_vector']['p50_ms']
paired_outputs={k:d['sha256'] for k,d in r['cases']['cpu_matched_vector']['cpu_reference_comparison'].items()}
assert len(r['cases'])==4 and r['n']==60 and r['warmup']==10
for name,q in r['cases'].items():
 cmp=q['cpu_reference_comparison']
 assert len(q['latency_ns'])==r['n']
 match=all(d['sha256']==paired_outputs[k] for k,d in cmp.items())
 executed=q.get('execution_metric_increments',{}).get('ExecuteTime',{})
 if name.startswith('xla'):
    assert executed=={'min':1,'max':1,'total':60} and q['counters']['ExecuteComputation']==60 and match and not q['fallback_counts']
 rows.append({'case':name,'n':r['n'],'warmup':r['warmup'],'P50_ms':q['p50_ms'],'P95_ms':q['p95_ms'],'P50_ratio_to_cpu_native':q['p50_ms']/cpu,'P50_ratio_to_cpu_matched':q['p50_ms']/pair,'loss':cmp['loss']['value'],'dw_max_abs_vs_cpu_native':cmp['weight_gradient']['max_abs'],'db_max_abs_vs_cpu_native':cmp['bias_gradient']['max_abs'],'updated_weight_max_abs_vs_cpu_native':cmp['updated_weight']['max_abs'],'updated_bias_max_abs_vs_cpu_native':cmp['updated_bias']['max_abs'],'five_outputs_match_CPU_tree_bits':match,'device_executes':executed.get('total'),'cpu_fallback_count':sum(q['fallback_counts'].values()) if name.startswith('xla') else None})
with (p/'act-update-latency.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=tuple(rows[0]));w.writeheader();w.writerows(rows)
summary=dict(scope=r['scope'],rows=rows,fixture_reference_loss=r['provenance']['loss'],fixture_reference_KL=r['provenance']['kl_constant'],p50='median 60 samples',p95='nearest rank, sorted sample #57 of 60',timing='Wall time, one thread on CPUs 48-51, CPU-affinity taskset, inter-benchmark global lock, per-chip exclusive lock. For device-resident operation the final readback of five outputs is outside timing; host-to-host transfers are inside the timed region.',additional_attempt={'outcome':'A first implementation that padded reduction axes with F.pad inside the device graph aborted during TTNN PadOp at runtime, before timed execution.','runtime_error':'MeshBuffer must be large enough to hold the tensor.','recovery':'Use sum of power-of-two pieces, preserving FP32 tree summation and eliminating the explicit device padding.','attribution':'Failure of this graph path; individual axes or buffers were not isolated.'},
sources={'dataset_window':'https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human/blob/8f81f044cbc65d9c1efbe5a302e8f9f4c16a86ed/data/chunk-000/episode_000000.parquet','checkpoint':'https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human/tree/ba73b2766f1371cdc133ca4efb97eb090d744625','policy_objective':'https://github.com/huggingface/lerobot/blob/b883328e6c95681ca90a18b102e4ae5e1f91e2bf/src/lerobot/policies/act/modeling_act.py#L149-L176',**r['provenance']['pins']})
(p/'summary.json').write_text(json.dumps(summary,indent=2))
files=['results.json','summary.json','act-head-fixture.pt','provenance.json','act-update-latency.csv','capture.py','capture.sh','bench.py','run.sh','package.py','act-update.mlir','capture.log','run.log','generated/watcher/kernel_names.txt','attempted-padding/bench.py','attempted-padding/run.log','attempted-padding/act-update.mlir']
with zipfile.ZipFile(p/'act-update-latency-evidence.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
 for name in files:z.write(p/name,name)
with zipfile.ZipFile(p/'act-update-latency-evidence.zip') as z:assert z.testzip() is None;print(len(z.namelist()),(p/'act-update-latency-evidence.zip').stat().st_size)
