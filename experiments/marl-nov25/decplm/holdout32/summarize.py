"""Score 32 independent paired seeds, keeping 3 overlapping validation seeds separate."""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from score import score

ROOT=Path(__file__).resolve().parent
SEEDS=list(range(61000,61032))
CONTROLS=[42100,42101,42102]

def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()

def wilson(n,total):
    z=1.959963984540054;p=n/total
    center=(p+z*z/(2*total))/(1+z*z/total)
    half=z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/(1+z*z/total)
    return [center-half,center+half]

def paired(first,second):
    count={'both_success':0,'first_only':0,'second_only':0,'both_fail':0}
    deltas=[]
    first_by_seed={r['seed']:r for r in first};second_by_seed={r['seed']:r for r in second}
    for seed in SEEDS:
        a,b=first_by_seed[seed],second_by_seed[seed]
        assert a['initial_actor_sha256']==b['initial_actor_sha256']
        u,v=a['local_success'],b['local_success']
        count['both_success' if u and v else ('first_only' if u else ('second_only' if v else 'both_fail'))]+=1
        deltas.append(int(v)-int(u))
    diff=np.array(deltas)
    bootstrap=np.random.default_rng(61032).choice(diff,(20000,len(diff)),replace=True).mean(axis=1)
    discord=count['first_only']+count['second_only']
    return dict(**count,rate_difference_second_minus_first=float(diff.mean()),
                paired_seed_bootstrap95=np.quantile(bootstrap,[.025,.975]).tolist(),
                two_sided_exact_mcnemar_p=float(binomtest(count['first_only'],discord).pvalue) if discord else 1.)

def equalities(first,second):
    a=np.load(first/'policy_io.npz');b=np.load(second/'policy_io.npz')
    qa=np.load(first/'state.npz')['qpos'];qb=np.load(second/'state.npz')['qpos']
    return {**{k:float(np.abs(a[k]-b[k]).max()) if a[k].shape==b[k].shape else None for k in a.files},
            'qpos':float(np.abs(qa-qb).max()) if qa.shape==qb.shape else None}

def main():
    arms={};summary={};controls={}
    for tr in ['cpu','tt-xla']:
        for ev in ['cpu','tt-xla']:
            arm=f'{tr}--{ev}'
            directory=ROOT/'rollouts'/arm
            batch=json.loads((directory/'batch.json').read_text())
            assert batch['seeds']==sorted(SEEDS+CONTROLS)
            rows=[score(directory/str(s)) for s in SEEDS]
            for r in rows:
                assert not any(r['fallback_counters'].values())
                r.pop('video_path');r.pop('video_sha256')
                for key in ['metrics_path','measurement_path','recorded_state_path']:
                    r[key]=str(Path(r[key]).relative_to(ROOT))
            arms[arm]=rows
            successes=sum(r['local_success'] for r in rows)
            summary[arm]=dict(episodes=32,successes=successes,success_fraction=successes/32,wilson95=wilson(successes,32),
                robot_failures=sum(r['robot_failure'] for r in rows),all_700_steps=sum(r['steps']==700 for r in rows),
                sustained_lift_trials=sum(r['longest_lift_s']>=.5 for r in rows),
                failure_modes={k:sum(r['success_reason']==k for r in rows) for k in sorted({x['success_reason'] for x in rows})},
                mean_linear_vector_rmse_m_s=np.mean([r['linear_vector_rmse_m_s'] for r in rows]),
                mean_height_mae_m=np.mean([r['frame_height_mae_m'] for r in rows]),
                mean_angular_rmse_rad_s=np.mean([r['angular_rmse_rad_s'] for r in rows]),total_wall_s=batch['wall_s'],
                clip=arm+'.mp4',source_checkpoint_sha256=batch['checkpoint_sha256'],
                inference_batch_rows=batch['forward_batch_rows'])
            controls[arm]=[]
            for seed in CONTROLS:
                raw=directory/str(seed);ref=ROOT.parent/'rollouts'/arm/str(seed)
                r,s=score(raw),score(ref)
                controls[arm].append(dict(seed=seed,original_success=s['local_success'],vectorized_success=r['local_success'],
                    initial_actor_equal=s['initial_actor_sha256']==r['initial_actor_sha256'],trace_max_abs=equalities(raw,ref)))
    comparisons={'cpu_train__cpu_vs_npu_inference':['cpu--cpu','cpu--tt-xla'],
                 'npu_train__cpu_vs_npu_inference':['tt-xla--cpu','tt-xla--tt-xla'],
                 'cpu_inference__cpu_vs_npu_training':['cpu--cpu','tt-xla--cpu'],
                 'npu_inference__cpu_vs_npu_training':['cpu--tt-xla','tt-xla--tt-xla']}
    paired_summary={label:dict(first=a,second=b,**paired(arms[a],arms[b])) for label,(a,b) in comparisons.items()}
    result=dict(seeds=SEEDS,independent_holdout_episodes=128,overlap_controls=12,excluded_from_holdout=CONTROLS,
                policy='The same Nov 25 CPU and TT-XLA checkpoints. No new training or seed selection by outcome.',
                scoring='Identical imported score.score function, same run_episode PhysX dynamics / observation noise / commands / collision monitors, 14 s at 50 Hz. Requires first >=0.5 s run of >=2 cm global clearance after 5 s to persist until 14 s and move >=10 cm, with no robot termination. Official drop threshold unspecified.',
                scene_sha256=json.loads((ROOT/'rollouts/cpu--cpu/batch.json').read_text())['scene_sha256'],
                source_sha256={n:sha(ROOT/n) for n in ['batch.py','run_batch.sh','summarize.py','montage.py']},
                scoring_source_sha256=sha(ROOT.parent/'score.py'), summary=summary, paired=paired_summary,
                all_seeds_have_matched_initial_obs=all(len({next(r['initial_actor_sha256'] for r in group if r['seed']==s) for group in arms.values()})==1 for s in SEEDS),
                controls=controls,episodes=arms)
    csv_fields=['seed','training','inference','local_success','success_reason','robot_failure','steps','longest_lift_s','first_sustained_lift_displacement_m','local_peak_min_corner_m','final_min_corner_m','linear_vector_rmse_m_s','frame_height_mae_m','angular_rmse_rad_s','initial_actor_sha256','policy_sha256']
    with (ROOT/'episodes.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=csv_fields,extrasaction='ignore');writer.writeheader()
        for group in arms.values():writer.writerows(group)
    (ROOT/'summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__':
    main()
