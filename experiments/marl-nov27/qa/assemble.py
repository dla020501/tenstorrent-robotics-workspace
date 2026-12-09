"""Gather the measured November 27 MAPush runs into the existing atlas."""
import csv
import hashlib
import io
import json
import shutil
import subprocess
import zipfile
from pathlib import Path
from paired import summarize

study=Path('/data/s2/minseok/marl-nov27')
site=Path('/workspace/workspace/outputs/vla-web')
mid,upper=study/'mid',study/'upper'
data=site/'dist/data'
media=site/'dist/media'
archive='mapush-adam27.zip'
tag='adam27/'
mid16='중간 정책 · PPO·Adam 10회 · 16환경'
mid300='중간 정책 · PPO·Adam 10회 · 저자 300환경'
online='중간 정책 · NPU 온라인 수집·PPO·Adam · 16환경'
upper4='상위 정책 · PPO·Adam 10회 · 시드 2026'
upper4b='상위 정책 · PPO·Adam 10회 · 독립 시드 4027'
order=[('cpu','cpu'),('cpu','tt'),('tt','cpu'),('tt','tt')]
name={'cpu':'CPU','tt':'NPU','pretrained':'공개 가중치'}
keys={'cpu':'cpu','tt':'xla'}
full=[]
files={}
group_sources={}
video_notes={}
def read(p):
    return json.loads(p.read_text())
def original(p):
    return subprocess.check_output(['git','show','7419680135e1445d69f47bf7fa380e0b8023dd9d:'+p],cwd=site)
def add(rel,blob):
    files[tag+rel]=blob
    return tag+rel
def includes(group,root,branch,paths):
    results=[]
    for p in paths:
        ident=add(branch+'/'+p,(root/p).read_bytes())
        results.append(ident)
    group_sources[group]=results
    return results
def save_csv(rows):
    content=io.StringIO(newline='')
    w=csv.DictWriter(content,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    return content.getvalue().encode('utf-8-sig')
def upload_clip(ep,p):
    assert p.stat().st_size and 'partial' not in p.name,p
    ident='mapush-adam27-'+p.stem
    dest=media/(ident+'.mp4')
    shutil.copyfile(p,dest)
    ep.update(movie=ident,video_sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
def build_arm(protocol,suite,tr,ev,rows):
    group=[]
    short=[]
    code=mid_code if suite.startswith('mid') else upper_code
    ref=tag+'rollouts/'+suite+'-'+tr+'-'+ev+'.csv'
    for row in rows:
        seed,slot,init,success,steps,dist,reason,movie=row
        assert isinstance(success,bool) and len(init)==64 and steps>0
        ep=dict(protocol=protocol,train=tr,eval=ev,seed=seed,slot=slot,initial_hash=init,success=success,steps=steps,
                metric_text=('성공' if success else '실패')+f' · {steps:,}스텝 · {dist:.3f} m',
                label=protocol+' · '+name[tr]+(' → ' if tr=='pretrained' else ' 학습 → ')+name[ev]+' 평가',ref=ref,archive=archive,
                origin='2026-11-27 PhysX 실측 궤적 촬영')
        if movie is not None:
            ep['video_code']=code
            upload_clip(ep,movie)
        group.append(ep)
        short.append(dict(training=tr,evaluation=ev,seed=seed,slot=slot,initial_sha256=init,success=success,steps=steps,final_distance_m=dist,termination=reason,video=ep.get('movie','')))
    full.extend(group)
    files[ref]=save_csv(short)
    return group

mid_code=includes('중간 정책 · Blackhole 학습과 폐루프 실행',mid,'mid',['resident_ppo.py','accurate_ops.py','evaluate.py','native_experiment.py','author_updated.py','online.py','recamera.py','env.sh','run_after.sh'])
upper_code=includes('상위 정책 · Blackhole 학습과 폐루프 실행',upper,'upper',['resident_ppo.py','prepare_reference.py','xla_precision.py','upper_tt.py','native_upper/xla_serve.py','native_upper/eval_native.py','native_upper/physics_server38.py','native_upper/render_native.py','xla.sh'])
includes('동일 gradient로 Adam만 비교',study/'adam_control','adam',['fixed_adam.py','summarize.py','epochs.csv','web.json','xla/adam.stablehlo.mlir'])
includes('학습·컴파일 원 기록',mid,'mid',['cpu-training.json','xla-training.json','online-collection.json','online-training.json','fixed-inputs.json','four-arms.json','logs/adam-xla.mlir','logs/backward-xla.mlir','logs/loss-xla.mlir','logs/isaac-camera.log'])
includes('상위 정책 수치 검증',upper,'upper',['train_cpu_primitive.json','train_xla_primitive.json','xla_stages.json','REPORT.md','primitive_update.stablehlo.mlir'])
includes('짝지은 평가의 집계 코드',study/'qa','analysis',['paired.py','compare_trace.py','matched-box-trajectory.json','box-separation.csv'])
for suite,protocol,train_method in [('mid16',mid16,None),('mid300',mid300,None),('midonline',online,'online')]:
    for tr,ev in (order if train_method is None else [('tt','tt')]):
        trainer=train_method or keys[tr]
        backend=keys[ev]
        rows=[]
        if suite=='mid300':
            prefix=f'author-{trainer}-trained-{backend}-seed0'
            src=read(mid/'author_runs'/(prefix+'.json'))
            assert src['num_envs']==300 and src['seed']==0 and src['subscenes']==0
            rr=src['rows']
        else:
            rr=read(mid/f'eval-{trainer}-{backend}.json')['episodes']
        for x in rr:
            seed=x.get('seed',0);slot=x['env_index']
            selected=slot==0 if suite=='mid300' else (seed,slot) in [(410,0),(412,1)]
            stem=(prefix if suite=='mid300' else f'{trainer}-{backend}-seed{seed}')+f'-env{slot}'
            movie=mid/'media'/(stem+'.mp4') if selected else None
            reason=x.get('reason') or ','.join(k for k,v in x['flags'].items() if v)
            rows.append((seed,slot,x['initial_sha256'],x['success'],x['steps'],x['distance_m'],reason,movie))
        build_arm(protocol,suite,tr,ev,rows)
for seed,protocol in [(2026,upper4),(4027,upper4b)]:
    for tr,ev in order:
        rows=[]
        for slot in range(4):
            stem=f'seed{seed}_{ev}_resident_{keys[tr]}_primitive_{slot}'
            x=read(upper/'native_upper'/(stem+'.json'))
            assert (seed,slot)==(x['seed'],x['slot'])
            p=upper/'native_upper/media'/(stem+'.mp4')
            rows.append((seed,slot,x['start_sha256'],x['success'],x['steps'],x['final_m'],x['reason'],p if p.is_file() else None))
        build_arm(protocol,'upper'+str(seed),tr,ev,rows)
assert len(full)==1312
for seed in (2026,4027):
    for tr in ('cpu','tt'):
        paths=sorted((upper/'native_upper').glob(f'seed{seed}_xla_resident_{keys[tr]}_primitive_?.json'))
        if not paths:
            continue
        assert len(paths)==4
        rows=[]
        for p in paths:
            x=read(p)
            movie=upper/'native_upper/media'/(p.stem+'.mp4')
            rows.append((x['seed'],x['slot'],x['start_sha256'],x['success'],x['steps'],x['final_m'],x['reason'],movie if movie.is_file() else None))
        build_arm(f'상위 정책 · 시드 {seed} · TT-XLA 직접 추론','upperXLA'+str(seed),tr,'tt',rows)
for ev in ('cpu','tt'):
    backend=keys[ev]
    rr=read(mid/f'eval-original-{backend}.json')['episodes']
    build_arm(mid16,'mid16','pretrained',ev,[(x['seed'],x['env_index'],x['initial_sha256'],x['success'],x['steps'],x['distance_m'],x['reason'],None) for x in rr])
    rr=read(mid/f'author_runs/author-original-trained-{backend}-seed0.json')['rows']
    build_arm(mid300,'mid300','pretrained',ev,[(0,x['env_index'],x['initial_sha256'],x['success'],x['steps'],x['distance_m'],','.join(k for k,v in x['flags'].items() if v),None) for x in rr])
extra=read(upper/'upper27_summary.json')
assert extra['provisional'] is False
checks={}
for x in extra['episodes']:
    if x['weights'] not in ['old_hybrid','author_cpu']:
        continue
    seed=x['seed']
    historical=x['weights']=='old_hybrid'
    tr='tt' if historical else 'cpu'
    suite='upper'+str(seed)+x['weights']
    protocol=f'상위 정책 · 시드 {seed} · '+('선형층 NPU·Adam CPU 대조' if historical else '저자 OpenRL CPU 학습 대조')
    rows=checks.setdefault((protocol,suite,tr,x['inference']),[])
    rows.append((seed,x['slot'],x['start_sha256'],x['success'],x['steps'],x['final_m'],x['reason'],upper/x['video'] if x['video'] else None))
for k,rows in checks.items():
    build_arm(*k,rows)
assert len(full)==1984 and sum('movie' in x for x in full)==30
pairs=summarize(full)
assert len(pairs)==4
suites={}
for e in full:
    cnt=suites.setdefault(e['protocol'],{}).setdefault(e['train']+'_'+e['eval'],[0,0])
    cnt[0]+=int(e['success']);cnt[1]+=1
summary=dict(protocols=suites,paired=pairs,recorded_episodes=len(full),filmed=sum('movie' in e for e in full))
src=add('summary.json',json.dumps(summary,ensure_ascii=False,indent=2).encode())
group_sources={'11월 27일 성공 수와 교차 평가': [src]+[k for k in files if k.startswith(tag+'rollouts/')],**group_sources}
with zipfile.ZipFile(data/archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as out:
    for key,blob in sorted(files.items()):
        out.writestr(key,blob)
    out.writestr('SHA256SUMS',''.join(hashlib.sha256(blob).hexdigest()+'  '+key+'\n' for key,blob in sorted(files.items())))
records=json.loads(original('marl/records.json'))
r=records[0]
r['previous_hybrid_primary']=r['arms']
r['previous_hybrid_protocol']=r['protocol']
r['primary_archive']=archive
r['additional_evidence']=[dict(file=archive,label='11월 27일 장치 학습·평가 코드와 측정값',views=list(files))]
r['episodes']=full+r['episodes']
r['code_groups']={**group_sources,**r['code_groups']}
r['resident_ppo']=summary
r['featured_pair']=[mid300,'tt',0,0]
r['scope']='Blackhole에서 두 Go1의 중간·상위 정책과 Adam을 각각 학습했다. 평가에서는 같은 시작 상태로 원본 Isaac Gym CPU PhysX를 다시 실행하고 정책의 학습 장치와 평가 장치를 교차했다.'
r['short_scope']='중간 actor·critic·Adam, PPO 10회'
r['protocol']='11월 27일 중간 정책. 같은 공개 가중치와 전이 1,600개에서 CPU 또는 Blackhole로 학습했다. 각 가중치로 저자 calculator의 같은 300개 시작 상태를 CPU와 TT-XLA에서 각각 평가했다. 성공은 원본 환경의 첫 종료 판정이다.'
parity=read(mid/'author_runs/author-xla-trained-xla-seed0-parity.json')
r['parity_value']=format(parity['command_mae'],'.8g')
r['parity_unit']='NPU 학습 가중치 · 동일 관측 구동 명령 MAE'
r['arms']=[]
for tr,ev in order:
    n,k=suites[mid300][tr+'_'+ev]
    r['arms'].append(dict(train=tr,eval=ev,value=f'{n}/{k}',note=f'{n/k:.1%} · 동일 300환경 · '+('CPU actor' if ev=='cpu' else 'TT-XLA actor'),short_note='중간 · 300환경'))
r['finding']='중간·상위 정책 모두 Blackhole에서 PPO 역전파와 Adam 상태 갱신을 마쳤다. 중간 정책을 학습한 뒤 저자 300환경에서 CPU→CPU '+r['arms'][0]['value']+', NPU→NPU '+r['arms'][-1]['value']+'를 기록했다.'
r['film_note']='11월 27일 촬영분은 지정한 대표 환경의 실제 Isaac Gym CPU PhysX 관절·물체 궤적을 재생한 영상이다. 중간 정책은 두 카메라로 촬영했다. 각 영상에서 측정값과 실행 코드를 열 수 있다. 25일 실험은 프로토콜 이름으로 구분한다.'
r['limits'].insert(0,['PyTorch 연산을 그대로 옮긴 PPO의 비유한 값','중간 정책의 기본 경로에서 첫 기울기 노름에 무한대가 나왔고, 상위 정책의 기본 LayerNorm 경로는 3번째 epoch에 actor 가중치가 비유한 값이 됐다. 연산을 분해한 뒤 같은 데이터를 사용해 각각 10회 갱신했다.'])
r['limits'].insert(1,['원본 센서·물리와 장기 학습','Isaac Gym의 CPU PhysX로 폐루프를 실행했다. 원본 카메라는 CUDA 그래픽 컨텍스트를 열지 못해 종료 코드 139였고, 영상은 저장한 물리 상태를 렌더링했다. 공개 가중치에서 추가 학습했으며 논문의 1억 스텝 재학습은 미측정이다.'])
(study/'qa'/'site-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
(site/'marl/records.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')
print(suites,summary['filmed'])
