"""Audit placement, reproducibility, numerical errors, video provenance and every paired first-episode outcome."""
from pathlib import Path
from collections import Counter
import csv,hashlib,json,re,subprocess
import numpy as np
import torch
from scipy.stats import binomtest
from resident_ppo import ROOT,save,WEIGHTS
from fixed_inputs import metric

def sha(p):
    return hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
def read(p):
    return json.loads((ROOT/p).read_text())

def pair(a,b):
    assert len(a)==len(b) and all(r['initial_sha256']==s['initial_sha256'] for r,s in zip(a,b))
    first=np.array([r['success'] for r in a],dtype=int)
    second=np.array([r['success'] for r in b],dtype=int)
    diff=second-first
    n10=int((diff==-1).sum());n01=int((diff==1).sum())
    draws=np.random.default_rng(381).choice(diff,size=(25000,len(a)),replace=True).mean(1)
    return dict(denominator=len(a),paired_initial_hashes=len(a),first_success=int(first.sum()),second_success=int(second.sum()),first_only=n10,second_only=n01,
                both_success=int(((first==1)&(second==1)).sum()),both_failure=int(((first==0)&(second==0)).sum()),delta_pp=float(diff.mean()*100),
                paired_bootstrap95_pp=(np.quantile(draws,[.025,.975])*100).tolist(),
                mcnemar_exact=float(binomtest(min(n10,n01),n10+n01,.5).pvalue) if n10+n01 else 1.,
                changed=[dict(seed=r.get('seed',0),env_index=r['env_index'],first=r['success'],second=s['success']) for r,s in zip(a,b) if r['success']!=s['success']])

def stats_for_state(cpu,xla):
    compare={}
    for key in ('params','grads','exp_avg','exp_avg_sq','action','value'):
        if key in ('exp_avg','exp_avg_sq'):
            a,b=[torch.cat([v[key].flatten() for v in d['state'].values()]) for d in (cpu,xla)]
        elif key in ('params','grads'):
            a,b=[torch.cat([v.flatten() for v in d[key].values()]) for d in (cpu,xla)]
        else:a,b=cpu[key],xla[key]
        compare[key]=metric(a,b)
    return compare

def main():
    from trajectory_drift import run as analyze_drift
    analyze_drift()
    media=read('media/index.json')
    lookup={r['trajectory']:r for r in media}
    for r in media:
        fp=ROOT/r['path']
        meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-threads','1','-count_frames','-show_entries','stream=codec_name,width,height,nb_read_frames','-of','json',str(fp)]))['streams'][0]
        assert meta['codec_name']=='h264' and [meta['width'],meta['height']]==r['dimensions'] and int(meta['nb_read_frames'])==r['frames'] and sha(r['path'])==r['sha256']
    arms=[];rows=[];groups={}
    for suite,pairs in [('16',[(t,e) for t in ('original','cpu','xla') for e in ('cpu','xla')]+[('online','xla')]),
                        ('300',[(t,e) for t in ('original','cpu','xla') for e in ('cpu','xla')])]:
        for t,e in pairs:
            file=f'eval-{t}-{e}.json' if suite=='16' else f'author_runs/author-{t}-trained-{e}-seed0.json'
            v=read(file);episode=v.get('episodes',v.get('rows'));groups[(suite,t,e)]=episode
            official=None
            if suite=='300':
                ll=(ROOT/file).with_suffix('.log').read_text()
                official=float(re.findall(r'success rate:\s*([\d.]+)',ll)[-1])
                assert abs(official-sum(r['success'] for r in episode)/300)<1e-6
            terminations=Counter()
            for r in episode:
                traj=r.get('trajectory','')
                view=lookup.get(traj)
                reason=r.get('reason') or ('goal' if r['success'] else '+'.join(k for k,v in r['flags'].items() if v))
                terminations[reason]+=1
                rows.append(dict(suite=suite,trainer=t,evaluator=e,seed=r.get('seed',0),env_index=r['env_index'],success=int(r['success']),
                      steps=r['steps'],initial_sha256=r['initial_sha256'],reason=reason,initial_distance_m=r['initial_distance_m'],final_distance_m=r['distance_m'],
                      trajectory=traj,trajectory_sha256=sha(traj) if traj else '',video=view['path'] if view else ''))
            arms.append(dict(suite=suite,trainer=t,evaluator=e,n=len(episode),success=sum(r['success'] for r in episode),source=file,official_rate=official,termination_counts=dict(terminations)))
    with (ROOT/'episodes.csv').open('w') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    pairs={}
    for s in ('16','300'):
        for t in ('original','cpu','xla'):
            pairs[f'{s}_{t}train_cpu_vs_xla_eval']=pair(groups[s,t,'cpu'],groups[s,t,'xla'])
        for e in ('cpu','xla'):
            pairs[f'{s}_{e}eval_cpu_vs_xla_train']=pair(groups[s,'cpu',e],groups[s,'xla',e])
            pairs[f'{s}_{e}eval_original_vs_xla_train']=pair(groups[s,'original',e],groups[s,'xla',e])
    evidence={}
    for i in (1,10):
        a,b=[torch.load(ROOT/'data'/f'{label}-epoch{i}.pt',weights_only=True) for label in ('cpu','xla')]
        evidence[f'epoch{i}']=stats_for_state(a,b)
    repeat={}
    for label in ('cpu','xla'):
        one,two=[torch.load(ROOT/f'data/{pref}-epoch10.pt',weights_only=True) for pref in (label,'repeat-'+label)]
        repeat[label]=stats_for_state(one,two)
        assert all(m['max_abs']==0 for m in repeat[label].values())
    resident=read('repeat-xla-training.json')
    assert resident['initial']==read('cpu-training.json')['initial']==read('xla-training.json')['initial']
    assert read('cpu-training.json')['batch_sha256']==resident['batch_sha256']
    last_repeat=torch.load(ROOT/'data/repeat-xla-epoch10.pt',weights_only=True)
    assert not resident['counters']['aten'] and not resident['counters']['fallback_ops']
    saved=torch.load(ROOT/'data/repeat-xla-resume.pt',weights_only=True)
    ir={name:dict(Counter(re.findall(r'stablehlo\.([a-z0-9_]+)',(ROOT/'logs'/f'{name}-xla.mlir').read_text()))) for name in ('loss','backward','adam')}
    state_numerics={}
    for k,s in saved['adam'].items():
        state_numerics[k]=dict(parameter_changed=resident['final_changes'][k]>0,parameter_max_abs_delta=resident['final_changes'][k],
           gradient_finite=bool(torch.isfinite(last_repeat['grads'][k]).all()),exp_avg_l2=float(s['exp_avg'].double().norm()),
           exp_avg_sq_l2=float(s['exp_avg_sq'].double().norm()),exp_avg_sq_nonnegative=bool((s['exp_avg_sq']>=0).all()))
    save('training-evidence.json',dict(fixed_training_error=evidence,repeat_identical=repeat,initial_parameter_hash_matches=len(resident['initial']),common_batch_sha256=resident['batch_sha256'],adjusted_stablehlo_operations=ir,resident_state_numerics=state_numerics,
        host_elapsed_with_checkpoints_seconds={label:[v['wall_seconds_with_diagnostics'] for v in read(f'repeat-{label}-training.json')['epochs']] for label in ('cpu','xla')},
        timing_scope='concurrent physical host; not a throughput comparison; epoch snapshots and device-to-host inspection included',scalar_placement=resident['scalar_state'],placement=resident['placement']['10'],fallback=resident['counters']['fallback_ops'],aten_counters=resident['counters']['aten'],metrics=resident['counters']['metrics']))
    upstream='https://github.com/collaborative-mapush/MAPush/tree/0e61e1bac03ed42300b48bb988d4a5b87cdee13b'
    out=dict(study='MAPush cuboid mid-level, 100M author checkpoint, native Py3.8 Isaac Gym CPU PhysX / single Blackhole TT-XLA',
       upstream=upstream,checkpoint_sha256=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),batch_sha256=sha('data/native-batch-cpu.pt'),
       setup=dict(samples=1600,physical_steps=800,robots=2,training_seed=701,noise_seed=381,epochs=10,trainable_parameters=10247,parameter_tensors=21,
          dtype='FP32, HiFi4, FP32 destination accumulation',scope='TT-XLA resident policy/value/loss/backward/clipping + two moments and parameter update; simulator/Walk These Ways control on CPU',
          train='public checkpoint and fresh Adam, learning rate 0.0005, epsilon 1e-5, betas 0.9/0.999, clip norm 10.0; PPO ratio 0.2, entropy 0.01, clipped Huber 10, ValueNorm, discount 0.99, GAE 0.95',
          batches='controlled CPU-collected and separate new TT-collected online experience with the same noise/seed',host_readbacks='diagnostics/checkpoint output and command to native physics; no training calculation uses host readbacks',
          small_suite='4 seeds 410–413 × 4 native environments; first episode per environment',large_suite='OpenRL original calculator seed=0, 300 parallel environments, default subscenes=0, source randomizations/resets before evaluation'),
       success_definition='Official first-episode finished flag (init_finished_buf). With random mid-level goals, general_dist=False and THRESHOLD=1.0, the cuboid center must reach strictly within 1 metre of the target in XY. Collision, tilt/nonfinite or time-limit termination before reaching the goal counts as failure.',
       arms=arms,paired=pairs,fixed_inputs=read('fixed-inputs.json'),training_evidence='training-evidence.json',final_errors=evidence['epoch10'],media=media,
       video_scope='two synchronized cameras replay true recorded Isaac PhysX positions/joint angles with the original Go1 MJCF meshes; direct Isaac camera GPU primary context unavailable on this host',
       previous_reference=dict(author_published_300=179,nov25_cpu_300=174,nov25_ttnn_hybrid_300=169),
       online=dict(collection=read('online-collection.json'),quality=read('online-quality.json'),training=json.loads((ROOT/'online-training.json').read_text())['counters']),
       official_300_act={t:read(f'author_runs/author-{t}-trained-xla-seed0-parity.json') for t in ('original','cpu','xla')},
       csv='episodes.csv',drift='trajectory-drift.json',scope_limit='10-epoch continuation from published 100M checkpoint; neither from-scratch learning nor reported performance at all training seeds was measured.')
    save('result.json',out)
if __name__=='__main__':main()
