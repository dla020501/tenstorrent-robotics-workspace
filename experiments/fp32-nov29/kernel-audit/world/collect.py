from pathlib import Path
import json,zipfile,hashlib,subprocess
root=Path(__file__).resolve().parent
def read(s):return json.loads((root/s).read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
r=read('results.json');base=read('wm_checked_three.json');history=read('original/wm_checked_three.json');ab=read('ablation.json');ctrl=read('affine-control.json')
assert history['cpu_finiteness']==base['cpu_finiteness'] and history['tt_finiteness']==base['tt_finiteness']
def nonfinite(a):return sum(a.get(k,0) for k in ('nan','posinf','neginf'))
assert [v['nonfinite_weights'] for v in ab['tt_centered']]==[0,0,0,9055] and [v['nonfinite_grads'] for v in ab['tt_centered']]==[0,0,0,0] and r['fallback']==[]
raw=[root/f for f in ('results.json','wm_checked_three.json','ablation.json','layer-control.json','affine-control.json','order-control.json','moment-control.json','cpu-health.json') if (root/f).exists()]
code=list(root.glob('*.py'))+list(root.glob('*.sh'))+list((root/'original').glob('*.py'))
summary=dict(scope=r['scope'],date='2026-11-29',source=dict(upstream='https://github.com/carlosferrazza/humanoid-bench',commit='cb1189039151c8aadaaa987b442da54383c87fab',source_path='tdmpc2/tdmpc2/common/layers.py',skills='https://github.com/tenstorrent/skills',skills_commit='fb21b800c5b4aa6351efd9110b7bc3d4eaae74f3'),stock=dict(original_record='original/wm_checked_three.json',new_record='wm_checked_three.json',cpu=base['cpu_finiteness'],tt=base['tt_finiteness'],cpu_loss=base['cpu_losses'],tt_loss=base['tt_losses']),separate_graph=dict(gradient_read_before_optimizer=nonfinite(r['stock_preoptimizer']['grad']['tt']),prestep_cpu_gradient_nonfinite=nonfinite(r['stock_preoptimizer']['grad']['cpu']),fresh_both_weights_exact=r['stock_preoptimizer']['before']['finite_max']==0,optimizer_controls={k:{p:nonfinite(a[p]) for p in ('weight','exp_avg','exp_avg_sq') if p in a} for k,a in r['comparisons'].items()},fixed_input_first_linear=r['first_step_layers'][0]['fixed_cpu_input_forward'],fixed_input_first_ln=r['first_step_layers'][1]['fixed_cpu_input_forward'],note='Reading gradients before optimizer changes lazy graph boundaries; comparisons within a run only. Finite subnormals/saturations separately counted as finite.'),only_change='Three LayerNorm modules replaced by pairwise mean and centered variance, rsqrt, same affine parameters. Same optimizer and source-level materialization schedule as stock.',CPU_original=ab['cpu_stock'],CPU_centered=ab['cpu_centered'],TT_centered=ab['tt_centered'],fallback=r['fallback'],causality='An erroneous LayerNorm execution path is implicated. Replacing it delayed the first nonfinite weights: 0, 0, 0, then 9055 of 9056 after update four, despite zero NaN/Inf gradients recorded in all four. CPU stayed finite; a unique cause of the last failure is not established. StableHLO is not a physical kernel trace.',files={str(p.relative_to(root)):sha(p) for p in raw+code})
mom=read('moment-control.json')['tt_centered']
assert [v['nonfinite_weights'] for v in mom]==[0,0,0,9055]
summary['fourth_step_control']=dict(variant='same centered-LayerNorm experiment with additional post-step moment snapshots, CPU Adam replay of the identical NPU gradient receipts',grad_max=[x['grad']['max_finite'] for x in mom],cpu_baseline_grad_max=[x['grad_max_abs'] for x in read('cpu-health.json')],tt_adam_second_moment_nonfinite=[x['actual_state']['exp_avg_sq']['nonfinite'] for x in mom],cpu_replay_second_moment_nonfinite=[x['cpu_replay_state']['exp_avg_sq']['nonfinite'] for x in mom],cpu_replay_weights_nonfinite=[x['cpu_replay_weights']['nonfinite'] for x in mom])
summary['order_control']={k:v['forward']['fp32_mae_finite'] for k,v in read('order-control.json').items() if isinstance(v,dict)}
(root/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
ev=raw+list(root.glob('control_*.mlir'))+list((root/'original').glob('*.json'))+[root/'original/wm_checked_three.log',root/'summary.json',root/'README.md']+list(root.glob('*.log'))
with zipfile.ZipFile(root/'world-model-kernel-audit.zip','w',zipfile.ZIP_DEFLATED) as z:
 for path in sorted(set(ev+code)):z.write(path,path.relative_to(root))
with zipfile.ZipFile(root/'world-model-kernel-audit.zip') as z:assert z.testzip() is None
print(sha(root/'world-model-kernel-audit.zip'))
