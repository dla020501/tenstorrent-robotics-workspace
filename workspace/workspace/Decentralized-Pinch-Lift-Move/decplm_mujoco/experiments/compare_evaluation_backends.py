"""같은500개 seed의 완료된 평가를 짝지어 비교한다. 논문 동등성 판정은 하지 않는다."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from ..report import atomic_json


def load_batch(directory):
    batch=json.loads((directory/'batch.json').read_text())
    if batch['status']!='completed' or batch['completed_episodes']!=batch['requested_episodes']:
        raise RuntimeError(f'완료되지 않은 평가입니다: {directory.name}')
    episodes={}
    for p in directory.glob('episode-*/result.json'):
        row=json.loads(p.read_text());seed=row['seed']
        if seed in episodes:raise RuntimeError(f'중복 seed: {seed}')
        episodes[seed]=row
    if len(episodes)!=batch['requested_episodes']:raise RuntimeError('완료 개수와 실제 episode 파일 개수가 다릅니다.')
    return batch,episodes


def paired_comparison(reference,candidate,bootstrap_samples=10000,comparison_kind='backend'):
    a,ra=load_batch(reference);b,rb=load_batch(candidate)
    fields=['scene_sha256','locomotion_checkpoint_sha256','high_noise','pose_mode',
            'seed_start','episode_seconds','domain_randomization','initial_jitter','collision_monitor_enabled','simulation_device']
    if comparison_kind=='backend':fields.append('checkpoint_sha256')
    elif comparison_kind=='policy':fields+=['backend','runtime_versions','source_sha256']
    else:raise ValueError('비교 종류는 backend 또는 policy여야 합니다.')
    for name in fields:
        if a[name]!=b[name]:raise RuntimeError(f'평가 조건 불일치: {name}')
    if set(ra)!=set(rb):raise RuntimeError('서로 다른 seed 집합')
    seeds=sorted(ra);rng=np.random.default_rng(20261016)
    indices=rng.integers(0,len(seeds),(bootstrap_samples,len(seeds)));metrics={}
    for name in ['linear_vector_rmse_m_s','linear_component_rmse_m_s','angular_rmse_rad_s','height_mae_m','height_rmse_m']:
        valid=[s for s in seeds if name in ra[s].get('tracking',{}) and name in rb[s].get('tracking',{})]
        if len(valid)!=len(seeds):
            metrics[name]={'available':False,'episodes_without_paired_tracking':len(seeds)-len(valid),
                'reason':'지표가 없는 episode를 임의로 제외하거나0으로 대체하지 않습니다.'};continue
        av=np.array([ra[s]['tracking'][name] for s in seeds]);bv=np.array([rb[s]['tracking'][name] for s in seeds]);delta=bv-av
        interval=np.percentile(delta[indices].mean(axis=1),[2.5,97.5])
        metrics[name]={'available':True,'paired_episodes':len(seeds),'reference_mean':float(av.mean()),
            'candidate_mean':float(bv.mean()),'candidate_minus_reference_mean':float(delta.mean()),
            'paired_bootstrap_95_ci':interval.tolist(),'bootstrap_samples':bootstrap_samples}
    thresholds=[]
    for threshold in [.02,.05]:
        counts={'neither':0,'reference_only':0,'candidate_only':0,'both':0}
        for seed in seeds:
            def below(row):
                entry=next((v for v in row.get('tracking',{}).get('payload_threshold_sensitivity',[]) if v['threshold_m']==threshold),None)
                return entry is None or entry['any_below_threshold_in_window']
            x,y=below(ra[seed]),below(rb[seed]);key='both' if x and y else 'reference_only' if x else 'candidate_only' if y else 'neither';counts[key]+=1
        thresholds.append({'threshold_m':threshold,'paired_outcomes':counts,
            'scope':'명시한 높이 기준의 민감도. 논문의 공식 드롭 판정으로 확인된 값이 아니다.'})
    return {'reference':a['id'],'candidate':b['id'],'paired_episodes':len(seeds),'condition_fields_checked':fields,
        'comparison_kind':comparison_kind,'reference_checkpoint_sha256':a['checkpoint_sha256'],
        'candidate_checkpoint_sha256':b['checkpoint_sha256'],
        'metrics':metrics,'threshold_sensitivity':thresholds,
        'reference_summary':a['summary'],'candidate_summary':b['summary'],
        'reference_runtime_versions':a.get('runtime_versions'),'candidate_runtime_versions':b.get('runtime_versions'),
        'paper_reproduced':False,'statistical_equivalence_claimed':False,
        'scope':('같은 backend·코드·버전의 후보 프로토콜에서 정책 가중치 차이를 짝지어 측정한다.' if comparison_kind=='policy' else '동일 후보 프로토콜에서 backend별 차이를 짝지어 측정한다.')+' 허용 가능한 성능 동등성 margin이나 논문 metric 정의는 임의로 정하지 않는다.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('reference',type=Path)
    parser.add_argument('candidates',nargs='+',type=Path);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--comparison-kind',choices=['backend','policy'],default='backend',help='policy는 같은 backend·코드·버전에서 가중치만 다른 평가를 대조')
    args=parser.parse_args();rows=[paired_comparison(args.reference,p,comparison_kind=args.comparison_kind) for p in args.candidates]
    source=Path(__file__).read_bytes();snapshot=args.output.with_suffix('.source.py.txt');snapshot.write_bytes(source)
    atomic_json(args.output,{'comparisons':rows,'analysis_source_sha256':hashlib.sha256(source).hexdigest(),
        'analysis_source_snapshot':snapshot.name,'bootstrap_seed':20261016,'paper_reproduced':False})
    print(json.dumps([{k:r[k] for k in ['reference','candidate','paired_episodes']} for r in rows]))


if __name__=='__main__':main()
