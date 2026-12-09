"""Aggregate complete native and transfer evaluations, retaining paired IDs and each simulator's denominator."""
import json
from collections import Counter,defaultdict
from pathlib import Path
import hashlib
import re
import numpy as np
from scipy.stats import binomtest

root=Path(__file__).resolve().parent

def arm_table(episodes):
    groups=defaultdict(list)
    for e in episodes:groups[(e['trained_on'],e['evaluated_on'])].append(e)
    return [{'trained_on':k[0],'evaluated_on':k[1],'n':len(v),'success':sum(e['success'] for e in v),'terminal_reasons':dict(Counter(e['reason'] for e in v))} for k,v in groups.items()]

def paired(left,right):
    assert len(left)==len(right)
    assert all(a['initial_sha256']==b['initial_sha256'] for a,b in zip(left,right))
    a=np.array([r['success'] for r in left],dtype=int)
    b=np.array([r['success'] for r in right],dtype=int)
    cpuonly=int(((a==1)&(b==0)).sum())
    ttonly=int(((a==0)&(b==1)).sum())
    draws=np.random.default_rng(410).choice(b-a,(20000,len(a)),replace=True).mean(axis=1)*100.
    return dict(n=len(a),left_only=cpuonly,right_only=ttonly,both=int((a*b).sum()),neither=int(((1-a)*(1-b)).sum()),
                right_minus_left_pp=float((b-a).mean()*100),paired_bootstrap_95pct_pp=np.quantile(draws,[.025,.975]).tolist(),
                exact_mcnemar_p=binomtest(min(cpuonly,ttonly),cpuonly+ttonly).pvalue if cpuonly+ttonly else 1.,
                initial_hash_matches=len(a))

def write_complete():
    primary=json.loads((root/'experiment.json').read_text())
    extra=json.loads((root/'extra.json').read_text())
    native=json.loads((root/'native_experiment.json').read_text())
    online=json.loads((root/'native_online.json').read_text())
    native_episodes=native['episodes']+online['episodes']
    transfer_episodes=primary['episodes']+extra['episodes']
    tags=['author-cpu-seed0','author-tt-seed0','author-cpu-seed1','author-tt-seed1','author-cpu-unpartitioned-seed1']
    docs=[json.loads((root/'author_runs'/f'{tag}.json').read_text()) for tag in tags]
    reports=[]
    for tag,d in zip(tags,docs):
        log=(root/'author_runs'/f'{tag}.log').read_text()
        score=float(re.findall(r'success rate:\s*([\d.]+)',log)[-1])
        assert abs(score-d['count']/d['num_envs'])<1e-6 and sum(row['success'] for row in d['rows'])==d['count']
        reports.append(dict(tag=tag,seed=d['seed'],evaluator=d['backend'],subscenes=d['subscenes'],num_threads_flag=d['num_threads'],n=d['num_envs'],
                            success=d['count'],official_score=score,official_finished_time_s=float(re.findall(r'finished time:\s*([\d.]+)',log)[-1]),
                            first_episode_flags=Counter(key for r in d['rows'] for key,v in r['flags'].items() if v),
                            log=f'author_runs/{tag}.log',raw=f'author_runs/{tag}.json',
                            modulo4=[dict(index_mod4=i,n=75,success=sum(r['success'] for r in d['rows'][i::4]),
                                    z_wave=sum(r['flags']['z_wave_term_buff'] for r in d['rows'][i::4])) for i in range(4)]))
    author=dict(reported_upstream=dict(success=179,n=300,rate=.596666693687439,seed=0),runs=reports,
                seed0_comparison=paired(docs[0]['rows'],docs[1]['rows']),seed1_four_subscenes_comparison=paired(docs[2]['rows'],docs[3]['rows']),
                seed1_subscene_ablation=paired(docs[2]['rows'],docs[4]['rows']),
                same_obs_tt={str(seed):json.loads((root/f'author_runs/author-tt-seed{seed}-parity.json').read_text()) for seed in (0,1)},
                recorded_examples=[r for d in docs for r in d['rows'] if 'video' in r])
    (root/'author300.json').write_text(json.dumps(author,indent=2))
    all_rows=[]
    for engine,eps in [('MuJoCo',transfer_episodes),('Isaac Gym CPU PhysX',native_episodes)]:
        all_rows.extend(dict(engine=engine,**r) for r in eps)
    for doc in docs:
        for r in doc['rows']:
            if 'video' in r:all_rows.append(dict(engine='Isaac Gym CPU PhysX original calculator',trained_on='original',evaluated_on=doc['backend'],
                    seed=doc['seed'],reason='goal' if r['success'] else '+'.join(k for k,v in r['flags'].items() if v),**r))
    summary=dict(
        source='https://github.com/collaborative-mapush/MAPush/tree/0e61e1bac03ed42300b48bb988d4a5b87cdee13b',
        commit=primary['commit'],checkpoint_sha256=primary['checkpoint_sha256'],tenstorrent_skills_commit='fb21b800c5b4aa6351efd9110b7bc3d4eaae74f3',
        device='Blackhole Galaxy logical chip 17, PCIe node 25, bus 0000:82:00.0, FW 19.13.1',
        runtime='TTNN 0.65.2.dev11169+g44d66500520, CPU PyTorch 2.11.0, Python 3.12.3. Native simulator Python 3.8 and PyTorch 2.1.0+cpu',
        native=dict(n=16,arms=arm_table(native_episodes),original_parity=native['same_weight']['original'],matched_training=native['matched_training'],
                    matched_evaluation={weight:paired(*[[r for r in native['episodes'] if r['trained_on']==weight and r['evaluated_on']==dev] for dev in ('cpu','tt')]) for weight in ('original','cpu','tt')},
                    official_cpu_output_reference=json.loads((root/'data/native-openrl-reference.json').read_text()),train_calls=native['training_calls']),
        transfer=dict(n=8,arms=arm_table(transfer_episodes),original_parity=primary['same_weight']['original'],low_tt=extra['frozen_locomotion']),
        author300=author,episodes=all_rows)
    (root/'manifest.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))

if __name__=='__main__':write_complete()
