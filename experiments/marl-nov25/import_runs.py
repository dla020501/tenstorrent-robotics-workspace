from pathlib import Path
import csv, hashlib, json, shutil, zipfile
from collections import defaultdict
import numpy as np
work=Path('/workspace/workspace')
base=Path('/data/s2/minseok/marl-nov25')
site=work/'outputs/vla-web'
dist=site/'dist'
def read(p):return json.loads(p.read_text())
def save(p,o):p.write_text(json.dumps(o,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def film(path,ident,expected=None):
    assert path.stat().st_size>5000,path
    h=sha(path)
    if expected:assert h==expected,path
    out=dist/'media'/(ident+'.mp4')
    if not out.exists() or sha(out)!=h:shutil.copy2(path,out)
    return {'movie':ident,'video_sha256':h}

from site_native import native_record,calculator_record
from site_holdout import holdout_record

def dev(k):return {'cpu':'CPU','tt':'NPU','tt-online':'NPU 온라인','pretrained':'저자 공개 가중치'}[k]
def label(prot,tr,ev):
    train='공개 가중치' if tr=='pretrained' else dev(tr)+' 학습'
    return prot+' · '+train+' → '+dev(ev)+' 평가'
def summarize(episodes,protocol,shortnote):
    arms=[]
    for tr,ev in [('cpu','cpu'),('cpu','tt'),('tt','cpu'),('tt','tt')]:
        a=[e for e in episodes if (e['protocol'],e['train'],e['eval'])==(protocol,tr,ev)]
        assert a,(protocol,tr,ev)
        value=f"{sum(x['success'] for x in a)}/{len(a)}"
        arms.append(dict(train=tr,eval=ev,value=value,note=shortnote+' · 성공 시드 '+(', '.join(str(x['seed'])+(('/'+str(x['slot'])) if x.get('slot') is not None else '') for x in a if x['success']) or '없음'),short_note=shortnote))
    return arms
def buildarchive(r,files):
    slug=r['slug']
    r['view_files']=list(dict.fromkeys(k for values in r['code_groups'].values() for k in values))
    r['view_files']=list(dict.fromkeys(r['view_files']+r['video_code']+[k for e in r['episodes']+r.get('group_films',[]) for k in e.get('video_code',[])]+list(e['ref'] for e in r['episodes']+r.get('group_films',[]))))
    assert not set(r['view_files'])-set(files),set(r['view_files'])-set(files)
    doc=site/'marl'/(slug+'.md')
    if doc.exists():files['연구결과.md']=doc
    r['episodes'].sort(key=lambda e:(e['protocol'],['pretrained','cpu','tt','tt-online'].index(e['train']),e['eval'],e['seed']))
    out=dist/'data'/(slug+'-evidence.zip')
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for member,file in sorted(files.items()):z.write(file,member)
        z.writestr('SHA256SUMS', ''.join(sha(p)+'  '+k+'\n' for k,p in sorted(files.items())))
    assert out.stat().st_size<25_000_000,(out,out.stat().st_size)

def map_record():
    b=base/'mapush';u=base/'mapush_upper'
    main=read(b/'experiment.json');extra=read(b/'extra.json')
    p1='중간 정책 · 직육면체';p2='상위 정책 · 장애물'
    files={};episodes=[]
    for p in [*b.glob('*.py'),b/'native_loader_probe.log',b/'runtime.sh',b/'experiment.json',b/'extra.json',b/'official_entrypoint.log',b/'isaac_cpu_probe.log',*b.glob('*.md'),*b.glob('data/*.pt'),*b.glob('data/*.json')]:
        files['mid/'+str(p.relative_to(b))]=p
    for p in [*u.glob('*.py'),u/'run.sh',*u.glob('*.md'),*u.glob('*.json'),*u.glob('*.npz'),*u.glob('*.pt')]:
        files['upper/'+str(p.relative_to(u))]=p
    for e in main['episodes']+extra['episodes']:
        tr={'original':'pretrained'}.get(e['trained_on'],e['trained_on'])
        ev='tt' if e['evaluated_on'].startswith('tt') else 'cpu'
        prot=p1 if e['evaluated_on']!='tt-locomotion' and tr!='tt-online' else ('중간·보행망 NPU' if e['evaluated_on']=='tt-locomotion' else 'NPU 온라인 수집')
        path=b/e['trajectory']; assert sha(path)==e['trajectory_sha256']
        ref='mid/'+str(path.with_suffix('.json').relative_to(b))
        files[ref]=path.with_suffix('.json')
        actions=np.load(path)['actions']
        ep=dict(protocol=prot,train=tr,eval=ev,success=e['success'],seed=e['seed'],steps=e['steps'],
            initial_hash=e['initial_sha256'],action_hash=hashlib.sha256(actions.astype('<f4').tobytes()).hexdigest(),
            metric_text=('성공' if e['success'] else '실패')+f" · 최단 {e['minimum_distance_m']:.3f} m",ref=ref,
            video_code=(['mid/extra_training.py','mid/render_rollouts.py'] if tr=='tt-online' or e['evaluated_on']=='tt-locomotion' else ['mid/run_experiment.py','mid/render_rollouts.py']),label=label(prot,tr,ev),**film(b/e['video'],'marl-mid-'+Path(e['video']).stem))
        episodes.append(ep)
    for stem,tr,ev in [('cpu_released','pretrained','cpu'),('tt_released','pretrained','tt'),('cpu_updated','cpu','cpu'),('tt_on_updated_cpu','cpu','tt'),('cpu_on_updated_tt','tt','cpu'),('tt_updated','tt','tt')]:
        for seed in range(2):
            key=f'eval_{stem}_{seed}';ref='upper/'+key+'.json';q=read(files[ref])
            episodes.append(dict(protocol=p2,train=tr,eval=ev,seed=seed,steps=q['steps'],success=q['success'],initial_hash=q['start_sha256'],
                metric_text=('성공' if q['success'] else '실패')+f" · 최단 {q['closest_m']:.3f} m",
                video_code=['upper/upper_rollout.py','upper/upper_ppo.py'],label=label(p2,tr,ev),ref=ref,**film(u/'media'/(key+'.mp4'),'marl-upper-'+key)))
    assert len(episodes)==76
    r=dict(name='MAPush',slug='mapush',environment='두 Go1 · MuJoCo',scope='두 Go1가 물체를 미는 중간 정책과 장애물을 고려하는 상위 정책을 저자 체크포인트에서 포팅했다.',
        short_scope='중간 actor·critic의 선형층, PPO 10회',protocol='중간 정책은 같은 1,600개 에이전트 관측과 초기 가중치로 10회 업데이트했다. 독립된 8개 시드에서 20초 안에 상자 중심과 목표의 평면 거리가 1 m 미만이면 성공이다.',
        episodes=episodes,arms=summarize(episodes,p1,'중간 정책 · 8시드'),upper_arms=summarize(episodes,p2,'상위 정책 · 2시드'),updates=10,parameters=main['trainable_parameters'],
        parity_value=f"{main['same_weight']['original']['executed_velocity_command']['mae']:.7f}",parity_unit='구동 속도 명령 MAE',
        finding='중간 정책은 CPU 학습 후 두 평가기 모두 2/8, NPU 학습 후 모두 3/8이었다. NPU 학습 가중치를 고정해도 성공한 시드 하나는 평가기에 따라 바뀌었다.',
        limits=[['원본 Isaac Gym 구동 중단','CPU PhysX 모드에서도 저자 Isaac Gym 플러그인이 libcuda.so.1을 요구했다. 상자와 두 Go1를 옮긴 MuJoCo 환경에서 측정했다.'],
                ['같은 성공 횟수에 숨은 시드별 차이','중간 정책 NPU 학습 가중치는 CPU 평가에서 시드 3·5·7, NPU 평가에서 0·5·7이 성공했다. 공개 가중치의 시드 5는 1 m 문턱에서 성공 여부가 갈렸다.']],
        film_note='중간 정책 영상은 저장된 관절·상자 궤적을 MuJoCo에서 렌더링했다. 상위 정책 영상은 장애물·목표가 있는 폐루프 실행에서 녹화했다.',
        code_groups={'중간 정책 포팅·학습':['mid/mapush_policy.py','mid/tt_backend.py','mid/mapush_sim.py','mid/run_experiment.py','mid/low_level_tt.py','mid/extra_training.py','mid/render_rollouts.py'],
        '상위 정책 포팅·학습':['upper/upper_checkpoint.py','upper/upper_tt.py','upper/upper_ppo.py','upper/upper_rollout.py','upper/upper_replay.py','upper/UPPER_README.md'],
        '측정과 원본 환경 오류':['mid/experiment.json','mid/extra.json','mid/data/openrl-reference.json','upper/replay.json','upper/ppo_cpu.json','upper/ppo_tt.json','mid/isaac_cpu_probe.log','mid/native_loader_probe.log','mid/official_entrypoint.log']},
        video_code=['mid/run_experiment.py','mid/render_rollouts.py','upper/upper_rollout.py'])
    native_record(r,files,b,u,read,sha,film,label,summarize,work)
    calculator_record(r,files,b,read,film,dist)
    buildarchive(r,files)
    return r
def dec_record():
    b=base/'decplm';q=read(b/'episode-manifest.json');parity=read(b/'replay.json')
    phys=base/'physics';files={};episodes=[]
    source_dir=base/'decplm-src-for-site'
    shutil.copy2(b/'decplm-source.zip',dist/'data/decplm-source.zip')
    with zipfile.ZipFile(b/'decplm-source.zip') as z:
        for member in z.namelist():
            if member.endswith('/'):continue
            assert not Path(member).is_absolute() and '..' not in Path(member).parts
            files[member]=Path(z.extract(member,source_dir))
    for p in [b/'episode-manifest.json',b/'sources.json',b/'training-comparison.json',b/'historical-500-rescore.json',b/'replay.json',b/'original-launch-with-gym.log',b/'original-preflight.json',b/'verified-videos.json',b/'divergence.json',b/'runtime-proof.json',b/'historical-long-rescore.json',b/'rescore_long.py',b/'zip-validation/verified.json',*b.glob('matched-tt-xla-scratch/result.json'),*b.glob('matched-cpu/result.json')]:
        files['study/'+str(p.relative_to(b))]=p
    files['nov25/divergence.py']=b/'divergence.py'
    shutil.copy2(b/'decplm-raw.zip',dist/'data/decplm-raw.zip')
    for folder in ['online-cpu','online-tt-xla']:
        for p in (b/folder).iterdir():
            if p.suffix in ['.json','.jsonl','.pt']:files['study/'+str(p.relative_to(b))]=p
    for p in [phys/'summary.json',work/'tt_isaac/mujoco_simulator_worker_v11.py',work/'tt_isaac/mujoco_simulator_audit.py',work/'tt_isaac/mujoco_batch16_control_timing.py',base/'make_physics.py']:
        files['physics/'+p.name]=p
    prot='CPU PhysX · 14초 운반'
    for e in q['episodes']:
        tr={'author':'pretrained','tt-xla':'tt','cpu':'cpu'}[e['training']];ev={'cpu':'cpu','tt-xla':'tt'}[e['inference']]
        path=Path(e['metrics_path']);ref='study/'+str(path.relative_to(b))
        for p in [path]:
            files['study/'+str(p.relative_to(b))]=p
        actions=np.load(path.with_name('policy_io.npz'))['actor_outputs']
        episodes.append(dict(protocol=prot,train=tr,eval=ev,success=e['local_success'],seed=e['seed'],steps=e['steps'],
            initial_hash=e['initial_actor_sha256'],action_hash=hashlib.sha256(actions.astype('<f4').tobytes()).hexdigest(),checkpoint_sha256=e['policy_sha256'],
            label=label('2 kg 운반',tr,ev),metric_text=('성공' if e['local_success'] else '실패')+f" · 최장 들기 {e['longest_lift_s']:.2f}초",
            ref=ref,**film(Path(e['video_path']),f"marl-decplm-{tr}-{ev}-{e['seed']}",e['video_sha256'])))
    assert len(episodes)==18
    r=dict(name='decPLM',slug='decplm',environment='두 Go2+D1 · CPU PhysX',scope='독립 관측만 쓰는 두 로봇이 2 kg 상자를 들어 운반한다. 상위 actor·critic과 Adam을 Blackhole TT-XLA로 포팅하고 고정된 하위 제어기를 함께 평가했다.',
        short_scope='상위 actor·critic·Adam, 온라인 PPO',protocol='양쪽에서 저자 가중치와 Adam 상태, 시드, 2개 2-로봇 환경, 24스텝, 반복 4회의 조건을 맞췄다. 각 장치가 자기 정책으로 수집한 384개 전이를 16회 업데이트했다. 성공은 아래 명시한 로컬 운반 기준이다.',
        arms=summarize(episodes,prot,'운반 · 3시드'),episodes=episodes,updates=16,
        parity_value=f"{parity['same_weights_cpu_vs_npu_actions']['author']['mae']:.3g}",parity_unit='상위 정책 행동 MAE',
        finding='동일 CPU 학습 가중치에서 CPU 평가는 1/3, NPU 평가는 0/3이었다. NPU 학습 후에는 둘 다 1/3이었다. 고정 입력에서 공개 정책의 행동 MAE는 1.35×10⁻⁷이었다.',
        limits=[['접촉이 누적되며 갈라진 운반 결과','CPU 학습 가중치로 시드 42102를 실행하면 CPU는 상자를 든 채 이동을 유지했고 NPU는 최저 지상고가 2 cm 기준 아래로 내려갔다. 같은 입력에서의 작은 행동 오차만으로 접촉 분기의 단일 원인을 특정할 수 없다.'],
                ['논문 환경과 성공률 재현 범위','저자의 Isaac Lab 실행은 의존성 단계에서 멈췄다. CPU ovphysx 장면의 로컬 14초 운반 기준과 논문의 무작위화·명령 추적·낙하 평가는 구분해야 한다.']],
        film_note='각 14초 회차의 CPU PhysX 상태를 저장하고 동일 관절·물체 궤적을 MuJoCo 카메라로 렌더링했다. 시뮬레이션과 영상 생성기는 서로 다르다.',
        code_groups={'학습·추론 포팅':['decplm_mujoco/backend.py','decplm_mujoco/policy.py','decplm_mujoco/train.py','decplm_mujoco/experiments/verify_native_ppo.py','nov25/run_online.sh','nov25/run_matched.sh'],
        '물리·평가·영상':['decplm_mujoco/physx_reference_env.py','nov25/rollout.py','nov25/replay.py','nov25/score.py','nov25/rescore_history.py','decplm_mujoco/experiments/render_physx_recording.py'],
        '실측값과 실행 조건':['study/replay.json','study/runtime-proof.json','study/zip-validation/verified.json','study/training-comparison.json','study/divergence.json','nov25/divergence.py','study/episode-manifest.json','study/matched-tt-xla-scratch/result.json','study/online-tt-xla/execution_proof.json','study/original-launch-with-gym.log'],
        '별도 NPU 물리 실험':['physics/mujoco_simulator_worker_v11.py','physics/mujoco_simulator_audit.py','physics/mujoco_batch16_control_timing.py','physics/summary.json']},
        video_code=['nov25/rollout.py','nov25/score.py','decplm_mujoco/experiments/render_physx_recording.py'])
    holdout_record(r,files,b,read,sha,film,label,summarize,dist)
    buildarchive(r,files)
    return r
if __name__=='__main__':
    records=[map_record(),dec_record()]
    save(site/'marl/records.json',records)
    print([(r['name'],len(r['episodes']),[a['value'] for a in r['arms']]) for r in records])
