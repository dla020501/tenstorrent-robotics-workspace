from pathlib import Path
import hashlib
import shutil

def holdout_record(r,files,b,read,sha,film,label,summarize,dist):
    h=b/'holdout32'
    s=read(h/'summary.json')
    assert s['all_seeds_have_matched_initial_obs'] and len(s['seeds'])==32
    groups=[]
    protocol='CPU PhysX · 독립 32시드'
    for p in [h/'batch.py',h/'run_batch.sh',h/'montage.py',h/'summarize.py',h/'summary.json',b/'trace-control.json',b/'action_trace_control.py']:
        section='holdout/' if p.parent==h else 'study/'
        files[section+p.name]=p
    shutil.copy2(b/'decplm-scene.zip',dist/'data/decplm-scene.zip')
    for arm,rows in s['episodes'].items():
        tr,ev=[s.replace('tt-xla','tt') for s in arm.split('--')]
        assert len(rows)==32
        ident='marl-holdout-'+tr+'-'+ev
        init=hashlib.sha256(''.join(e['initial_actor_sha256'] for e in sorted(rows,key=lambda v:v['seed'])).encode()).hexdigest()
        for e in rows:
            path=h/e['metrics_path']
            ref='holdout/'+str(path.relative_to(h));files[ref]=path
            r['episodes'].append(dict(protocol=protocol,train=tr,eval=ev,seed=e['seed'],steps=e['steps'],success=e['local_success'],
                initial_hash=e['initial_actor_sha256'],checkpoint_sha256=e['policy_sha256'],ref=ref,
                metric_text=('성공' if e['local_success'] else '실패')+f" · 최장 들기 {e['longest_lift_s']:.2f}초",montage_id=ident))
        group=s['summary'][arm]
        groups.append(dict(protocol=protocol,train=tr,eval=ev,seed=None,steps=700,success=None,initial_hash=init,ref='holdout/summary.json',
            label=label('홀드아웃 32화면',tr,ev),metric_text=f"운반 성공 {group['successes']}/32",
            video_code=['holdout/batch.py','holdout/montage.py'],**film(h/(arm+'.mp4'),ident)))
    r['three_seed_arms']=r['arms']
    r['arms']=summarize(r['episodes'],protocol,'운반 · 32시드')
    r['group_films']=groups
    r['protocol']='저자 초기 가중치·Adam 상태에서 각 장치가 동일 설정으로 수집한 384개 에이전트 전이를 온라인 PPO로 16회 갱신했다. 이후 고정한 두 체크포인트를 독립된 같은 32개 시드(61000–61031)에서 아래의 14초 운반 기준으로 평가했다.'
    a=[v['value'] for v in r['arms']]
    r['finding']=f'독립 32시드에서 CPU 학습 가중치는 CPU 평가 {a[0]}, NPU 평가 {a[1]}가 성공했다. NPU 학습 가중치는 각각 {a[2]}와 {a[3]}였다.'
    r['film_note']+=' 32시드 영상은 각 회차에서 측정한 자세와 궤적을 한 화면의 32개 칸으로 재구성했다. 각 칸에 시드를 표시했다.'
    r['code_groups']['32시드 교차 평가']=['holdout/batch.py','holdout/summarize.py','holdout/montage.py','holdout/summary.json','study/trace-control.json','study/action_trace_control.py']
