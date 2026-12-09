"""Collect the experiments into the public report. The training script outputs are the inputs."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from statistics import mean
import hashlib,json,shutil,csv,subprocess
D=Path(__file__).resolve().parent
site=Path('/workspace/workspace/outputs/blackhole-vla-training-public')
out=site/'dist';data=out/'data';code=out/'code';clips=out/'clips'
def read(path):return json.loads(path.read_text())
def copy(source,folder,name=None):
    target=folder/(name or source.name)
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(source,target)
    return target.relative_to(out).as_posix()
def url(folder,source,name=None):return copy(source,folder,name)
def fmt(x):return f'{x:.6f}'
def counts(pairs):
    total=len(pairs)
    return f'학습 전 {sum(int(a) for a,b in pairs)}/{total}, 후 {sum(int(b) for a,b in pairs)}/{total}'
def exactpairs(rows,base='base',post='tt'):
    d={(r['init'],r['state']):r for r in rows}
    pairs=[]
    for i in sorted(set(k[0] for k in d)):
        if (i,base) in d and (i,post) in d:
            a,b=d[i,base],d[i,post]
            assert a['initial_sha256']==b['initial_sha256'] and a['eval']==b['eval']
            pairs.append((a['success'],b['success']))
    return pairs
def reg_roll(arm):
    rs=reg[arm]['rollouts'];return '같은 초기 상태에서 CPU 추론기로 평가해 '+counts([(rs[0]['success'],rs[1]['success'])])+' 성공했습니다.'
def pair(name,desc,source_a,source_b,label_a='추가 학습 전',label_b='NPU 학습 후'):
    idx=len(pairs)+1
    aa=copy(source_a,clips,f'pair-{idx}-before.mp4');bb=copy(source_b,clips,f'pair-{idx}-after.mp4')
    pairs.append(dict(name=name,description=desc,videos=[[aa,label_a],[bb,label_b]]))
def source_files(folder,names):
    for name in names:copy(D/folder/name,code/folder)
def row(i,name,fit,test,roll,links):models.append(dict(id=i,name=name,fit=fit,test=test,roll=roll,links=links))
models=[];extended=[];pairs=[];files=[]
# Four source-model action projections.
demo=D/'demo';demo_file=copy(demo/'vla-learning-controls.json',data);demo_report=read(demo/'vla-learning-controls.json')
demo_zip=copy(demo/'vla-learning-code.zip',code)
for slug,title,entry,head in [('pi0','π₀','pi0_torch','행동 출력층'),('openvla-oft','OpenVLA-OFT','oft_torch','7B 모델의 마지막 회귀층'),('vla-adapter','VLA-Adapter','adapter_torch','Object-Pro의 최종 행동층'),('mergevla','MergeVLA','merge_tall','4개 전문가를 고정 병합한 정책의 마지막 층')]:
    r=demo_report['results'][slug];t=r['before_after']['tt'];c=r['before_after']['cpu'];delta=r['update']['tt']
    fit=f"{head}. NPU 경로로 두 번 갱신해 {delta['elements']:,}개 중 {delta['changed']:,}개 값이 바뀌었습니다. 학습 손실 {fmt(t['train_before'])} → {fmt(t['train_after'])}."
    test=f"별도 시연 9개의 평균 손실 {fmt(t['held_out_before'])} → {fmt(t['held_out_after'])}, {t['held_out_improved']}/9 개선. CPU 학습 후 {fmt(c['held_out_after'])}."
    by={}
    for p in r['matched_rollouts']:by.setdefault(p['eval'],[]).append((p['pre_success'],p['post_success']))
    roll=' · '.join(('CPU' if k=='cpu' else 'NPU')+' 추론 '+counts(v) for k,v in by.items())
    if not roll:raise ValueError('missing base/post: '+slug)
    comparison=' · '.join(('CPU' if p['eval']=='cpu' else 'NPU')+f" 상태 {p['init_id']} {p['pre_steps']}→{p['post_steps']}스텝" for p in r['matched_rollouts'])
    roll+=' 성공 ('+comparison+'). 백본은 CPU에 고정했습니다.'
    if any(p['trained_observation']!='fresh' for p in r['matched_rollouts']):roll+=' 이전 완료 기록을 함께 쓴 비교는 원시 결과에 표시했습니다.'
    if slug=='pi0':fit+=' 32개 출력 중 실제 행동 7축만 손실에 들어가며, 그 7축에 해당하는 7,175개 값 가운데 7,167개가 바뀌었습니다.'
    if slug=='pi0':roll+=' 별도 공식 TTNN 추론 정책은 초기 상태 5개 모두 성공했습니다.'
    if slug=='vla-adapter':roll+=' 256회 갱신 결과는 위 학습 곡선에 별도로 표시했습니다.'
    py=copy(demo/(entry+'.py'),code/'demo')
    row(slug,title,fit,test,roll,[[demo_file,'초기 가중치·시연별 오차·rollout'],[py,'실행 코드']])
files.append([[demo_zip,'π₀·OpenVLA-OFT·VLA-Adapter·MergeVLA 코드 ZIP'],[demo_file,'두 번 갱신한 시연별 결과']])
# Label alignment control in the original action head's training mode.
ctrl96=read(demo/'results/adapter-extended.json')
ctrljson=copy(demo/'results/adapter-extended.json',data,'adapter-96-control.json')
ctrlcode=copy(demo/'adapter_extended.py',code/'demo')
aligned=ctrl96['arms']['tt'];cpu96=ctrl96['arms']['cpu'];shifted=ctrl96['arms']['cpu-shift-labels']
ci=aligned['heldout_paired_mean_diff_95pct_trajectory_bootstrap']
part=next(r for r in models if r['id']=='vla-adapter')
part['test']+=f" 별도 96회 학습에서는 보류 시연 {aligned['heldout_trajectories_improved']}/9개에서 개선했습니다."
part['links'] += [[ctrljson,'96회 정답 순서 대조'],[ctrlcode,'정답 순서 대조 코드']]
extended.append(dict(id='adapter-control',title='VLA-Adapter · 정답 행동을 바꿔 본 96회 대조',metric='정규화 행동 L1',method='학습 시연 8개와 보류 시연 9개에서 각각 세 프레임을 골랐습니다. 실제 행동과 올바르게 짝지은 CPU·NPU 학습을, 같은 입력에 다른 시연 창의 행동을 붙인 CPU 대조와 비교했습니다. 원본 코드의 학습 모드에서 특징을 뽑고 고정했습니다. NPU는 최종층의 순전파와 가중치 기울기를 계산했고, CPU는 편향 기울기와 SGD를 계산했습니다.',caption='정답을 올바르게 짝지은 학습, 각 프레임에서 다음 8개 행동의 7축.',rows=[[step,aligned[k]['train_mean'],aligned[k]['heldout_mean'],cpu96[k]['heldout_mean']] for step,k in [(0,'before'),(96,'after')]],conclusion=f"보류 시연 {aligned['heldout_trajectories_improved']}/9개에서 L1이 줄었습니다. 시연 단위 부트스트랩에서 평균 변화의 95% 구간은 [{ci[0]:.6f}, {ci[1]:.6f}]였습니다. 정답을 어긋나게 붙인 CPU 대조는 {shifted['before']['heldout_mean']:.6f} → {shifted['after']['heldout_mean']:.6f}로 악화했습니다. 이 대조는 시연의 행동을 학습했는지 판별합니다.",links=[[ctrljson,'세 대조군·부트스트랩·장치 증거'],[ctrlcode,'실험 코드']]))
ctrl_pairs=demo_report['extended_adapter']['matched_rollouts']
for match in ctrl_pairs:
    tag='CPU' if match['eval']=='cpu' else 'NPU'
    activity=lambda success: '성공' if success else '실패'
    extended[-1]['conclusion']+=f" 초기 상태 {match['init_id']} {tag} 추론은 훈련 전 {match['pre_steps']}스텝 {activity(match['pre_success'])}, 훈련 후 {match['post_steps']}스텝 {activity(match['post_success'])}였습니다."
extended[-1]['links'].append([demo_file,'같은 초기 상태의 96회 전후 rollout'])
files.append([[ctrljson,'VLA-Adapter 96회 실제 정답·어긋난 정답 세 대조군'],[ctrlcode,'대조군 학습 코드']])
# Models with zero-init correction heads, DiT or action expert.
e=D/'expert';expert_file=copy(e/'public/expert-summary.json',data);expert=read(e/'public/expert-summary.json')
raw=copy(e/'public/expert-raw.json',data);expzip=copy(e/'public/expert-replay.zip',code)
for slug,k,title,head,script in [('groot','groot','GR00T N1.5','동결 GGUF 정책에 추가한 행동 보정층','residual_gain.py'),('octo','octo','Octo-Small','동결 GGUF 정책에 추가한 행동 보정층','extended_train.py'),('dreamvla','dream','DreamVLA','DiT의 마지막 행동 투영층','dream_gain.py'),('smolvla','smol','SmolVLA','행동 전문가의 117개 선형층','smol_gain.py')]:
    v=expert['two_updates'][k];q=v['fixed_evaluators']['cpu'];t=q['train'];h=q['new_holdout']
    fit=f"{head}. 두 번의 갱신 전후 학습 손실 {fmt(t['base'])} → {fmt(t['npu_trained'])}."
    test=f"미사용 시연 5개·10개 창, 같은 CPU 평가기에서 오차 {fmt(h['base'])} → {fmt(h['npu_trained'])}, CPU 학습 후 {fmt(h['cpu_trained'])}. {h['tt_improved_windows']}/10개 창 개선."
    pairs_by_device={}
    for ev in ('cpu','tt'):
        rr=[a for a in v.get('matched_rollouts',[]) if a['eval']==ev]
        pr=exactpairs(rr)
        if pr:pairs_by_device[ev]=pr
    roll=' · '.join(('CPU' if k=='cpu' else 'NPU')+' 추론 '+counts(vv) for k,vv in pairs_by_device.items())+' 성공.'
    if slug=='octo':roll+=' NPU 추론의 초기 상태 2는 280스텝 실패에서 224스텝 성공으로 바뀌었습니다. 위의 128회 실험은 훈련 시연과 배치도 다릅니다.'
    if slug=='groot':roll+=' 두 훈련 창에서는 오차가 줄었지만 새 시연의 평균 오차는 커졌습니다.'
    if slug=='smolvla':roll+=' 원래 99,880,992개 학습 파라미터의 전문가에서 행렬 연산을 옮겼고, 정규화·어텐션 코어·SGD는 CPU에 뒀습니다.'
    if slug=='dreamvla':roll+=' 공개 정책과 NPU 학습 가중치는 이 초기 상태에서 종료 기록에서 각각 151·140스텝에 성공했습니다. 새 학습 전 영상 촬영은 시간 제한에 도달해 이 집계에서 제외했습니다.'
    row(slug,title,fit,test,roll,[[expert_file,'시연·초기 상태별 결과'],[copy(e/script,code/'expert'),'실행 코드']])
files.append([[expzip,'GR00T·Octo·DreamVLA·SmolVLA 코드와 120창 학습 입력 ZIP'],[raw,'원시 시연 오차·rollout']])
# Four harder-to-deploy policies.
rd=D/'regression';reg=read(rd/'summary.json');regfile=copy(rd/'summary.json',data,'other-vlas.json')
regzip=copy(rd/'source-and-evidence.zip',code,'other-vlas.zip')
v=reg['humanvla'];h=v['offline']['tt'];c=v['closed_loop']
row('humanvla','HumanVLA','공개 student의 최종 행동층. OMOMO 동작 011의 64개 예시로 다음 관절 목표를 두 번 학습했습니다.',
    f"다른 동작 013의 185프레임에서 관절 목표 MAE {fmt(h[0])} → {fmt(h[1])}. CPU 학습 후 {fmt(v['offline']['cpu'][1])}.",
    f"같은 CPU PhysX에서 시작 프레임 5곳의 추적 오차가 평균 {fmt(c['initial']['joint_mae'])} → {fmt(c['tt']['joint_mae'])} rad. 카메라·가구 없는 자세 추적이며 원래 가구 이동은 미측정입니다.",[[regfile,'관절 오차·장치'],[copy(rd/'human_motion.py',code/'regression'),'학습·PhysX 코드']])
for slug,display,head,key,action,raw_metric in [('divla','Diffusion-VLA','U-Net 조건 투영층','noise_loss','normalized_action_mae','정규화한 행동 MAE'),('dexvla','DexVLA','ScaleDP-L 최종 행동층','noise_loss','normalized_action_mae','정규화한 행동 MAE'),('edgevla','EdgeVLA','Qwen2 시각 투영층','teacher_forced_ce','mean_absolute_bin_error','토큰 빈 번호 절대 오차')]:
    k='edge' if slug=='edgevla' else slug;v=reg[k];m=v['metrics'];f=v['fit']['tt']
    source='LIBERO 시연 12개' if k=='edge' else '훈련에 쓰지 않은 에피소드 48의 겹치지 않는 6개 창'
    constraint={'divla':'완성된 모델 가중치와 원저자의 실물 과제 환경을 확보하지 못해 ALOHA 전이에서 평가했습니다.','dexvla':'공개 Stage 1에 최종층이 없어 초기화했습니다. ALOHA 전이 결과이며 Stage 3 실물 성공률은 미측정입니다.','edge':'저자 체크포인트 미확보·토크나이저 제약으로 초기화한 투영층과 대체 디코더를 사용했습니다.'}[k]
    if k=='edge':constraint+=' 실제 디코더의 보류 정답 토큰은 84개 중 전후 모두 0개였습니다.'
    row(slug,display,f"{head} 두 번 갱신. 학습 손실 {fmt(f['before'])} → {fmt(f['after'])}.",
        f"{source}에서 손실 {fmt(m[key]['initial'])} → {fmt(m[key]['tt'])}, {raw_metric} {fmt(m[action]['initial'])} → {fmt(m[action]['tt'])}.",
        reg_roll(k)+' '+constraint,[[regfile,'가중치·보류 오차·rollout'],[copy(rd/('edge_train.py' if k=='edge' else 'dex.py'),code/'regression'),'학습 코드']])
files.append([[regzip,'HumanVLA·DexVLA·Diffusion-VLA·EdgeVLA 실행 코드와 원시 증거 ZIP'],[regfile,'보류·rollout 결과']])
for f in rd.glob('videos/*mp4'):
    if 'human-motion' not in f.name or 'frame10.' in f.name:copy(f,clips/'regression')
# Extended VLA-Adapter experiment.
ad=D/'adapter-extended';a=read(ad/'summary.json');adfile=copy(ad/'summary.json',data,'adapter-256.json')
for f in ['train.py','features.py','roll.py','policy.py']:copy(ad/f,code/'adapter')
archive=copy(ad/'replay.zip',code,'adapter-256-inputs-code.zip')
cv=a['curve'];assert cv['cpu']['weights_after']==cv['tt']['weights_after'];t=cv['tt']['curve'];c=cv['cpu']['curve'];pairs_ad=a['rollouts'];ad_counts=counts([(r['baseline']['success'],r['post']['success']) for r in pairs_ad])
extended.append(dict(id='adapter',title='VLA-Adapter · 마지막 행동층 256회',metric='정규화 행동 L1',
    method='LIBERO Object 원래 체크포인트를 고정하고 24개 시연·72개 창에서 최종 896→7 투영만 학습했습니다. 미사용 시연 12개·36개 창을 별도로 평가했습니다. 입력은 실제 양쪽 카메라와 상태·과제 문장으로 얻은 고정 특징입니다. 증강 없는 행동 복제이며, 순전파·기울기·SGD는 선택한 장치에서 계산했습니다.',
    caption='동일한 CPU 평가기에서 측정한 정규화 행동 L1. 각 창은 다음 8개 행동의 7축입니다.',
    rows=[[int(k),v['train']['action_l1'],v['holdout']['action_l1'],c[k]['holdout']['action_l1']] for k,v in t.items()],
    conclusion=f"별도 시연 {a['holdout_improved_trajectories']}/12개에서 오차가 줄었습니다. 같은 CPU 추론기로 평가한 과제 성공은 {ad_counts}였습니다. 시연 단위 평균 오차 변화의 부트스트랩 95% 구간은 [{a['holdout_delta_after_minus_before_ci95'][0]:.6f}, {a['holdout_delta_after_minus_before_ci95'][1]:.6f}]였습니다. CPU·NPU 최종 가중치의 최대 절대차는 {a['cpu_npu_max']:.3g}이고 최종 SHA-256도 같습니다. 이 실험에서는 같은 추론기에 어느 장치의 가중치를 넣어도 같은 정책입니다.",
    links=[[adfile,'12개 시연과 5개 시작 상태 원시 결과'],['code/adapter/train.py','SGD 실험 코드'],[archive,'재실행용 실제 특징·가중치·코드 ZIP']]))
physics=read(ad/'physics-state4.json')
physfile=copy(ad/'physics-state4.json',data,'adapter-256-state4-physics.json')
physcode=copy(ad/'physics.py',code/'adapter')
assert physics['tt']['success'] and not physics['initial']['success']
extended[-1]['conclusion']+=f" 초기 상태 4에서 물체와 바구니 중심의 마지막 수평 거리는 {physics['initial']['final_xy_distance_m']*100:.2f}cm → {physics['tt']['final_xy_distance_m']*100:.2f}cm였습니다. 원래 정책도 물체를 들었지만 바구니에 넣지 못했습니다."
extended[-1]['links'] += [[physfile,'137·280스텝의 물체 좌표와 바구니 안착 판정'],[physcode,'행동 궤적 물리 재생 코드']]
files.append([[archive,'VLA-Adapter 256회 입력·초기값·최종값·실행 코드'],[adfile,'학습 곡선과 5개 rollout 쌍']])
oc=expert['extended_octo'];t=oc['by_backend']['tt']['curve'];c=oc['by_backend']['cpu']['curve']

# Actual weight labels from the Octo runner are retained in the raw record.
def ext_roll(rows):
    states={r['state'] for r in rows}
    if len(states)!=2 or 'base' not in states:return []
    return exactpairs(rows,'base',next(iter(states-{'base'})))
nc=[(r['base_success'],r['trained_success']) for r in oc['paired_rollouts_cpu']]
assert len(nc)==3
nt=[(r['base_success'],r['trained_success']) for r in oc['paired_rollouts']]
assert len(nt)==3
nt_outcome=(' 같은 ×8 NPU 추론기에서도 '+counts(nt)+' 성공했습니다.') if nt else ''
extended.append(dict(id='octo',title='Octo-Small · 잔차 행동층 128회',metric='6축 행동 MSE',
    method='10개 훈련 시연·60개 창으로 6,168개 파라미터의 잔차층을 학습하고, 다른 시연 10개·60개 창에서 검증했습니다. 고정한 GGUF 백본의 특징을 사용했고, 잔차층의 순전파·기울기·SGD를 선택한 장치에 뒀습니다.',
    caption='같은 CPU 평가기에서 측정한 다음 4개 행동의 팔 6축 MSE.',
    rows=[[int(k),v[0],v[1],c[k][1]] for k,v in t.items()],
    conclusion=f"보류 시연 10개 중 9개에서 오차가 줄었습니다. 같은 CPU 추론기로 비교한 과제 성공은 {counts(nc)}였습니다. 초기 상태 0에서 원래 정책은 물체를 26.74cm 들어 197스텝에 성공했고 갱신 후에는 물체를 들어 올리지 못해 280스텝에 종료됐습니다."+nt_outcome,
    links=[[expert_file,'가중치·시연·시드별 평가'],['code/expert/extended_train.py','128회 학습 코드']]))
# Continue with OpenVLA and the three reinforcement-learning policies below.
op=D/'openrl';long=read(op/'long-train.json');hold=read(op/'extended-metrics.json');old=read(op/'holdout-metrics.json');first=read(op/'new-control.json');last=read(op/'trained96/new-control.json')
assert 'success'in first and 'success'in last and first['initial_observation_sha256']==last['initial_observation_sha256']
open_metrics=copy(op/'extended-metrics.json',data);open_rl=copy(op/'training-replay.json',data);old_metrics=copy(op/'holdout-metrics.json',data)
for f in ['long-train.json','training-supervised.json','new-control.json','heldout-split.json','npu-holdout.json','npu-rollout.json','npu-rollout96.json']:
    copy(op/f,data/'openrl')
copy(op/'trained96/new-control.json',data/'openrl','rollout-96.json')
for f in ['longer.py','open_update.py','rl_resident.py','offline.py','rollout96.py','author_probe.py']:copy(op/f,code/'openrl')
oz=copy(op/'openrl-code-evidence.zip',code)
opframe=copy(op/'extended-frame-scores.json',data)
cecheck=copy(D/'check_token_scores.py',code/'openrl')
files.append([[opframe,'OpenVLA 프레임별 토큰·로그 확률'],[open_metrics,'파일과 대조할 측정값'],[cecheck,'표준 Python으로 보류 CE·정답 수 재계산']])
opr=copy(op/'summary.json',data,'openrl-summary.json')
def hx(step,device):return hold['results']['original/none' if step=='0' else 'OpenVLA-step'+step+'/'+device]['same-task']['full_vocab_token_CE']
ocr=[]
for step in ('0','1','6','24','96'):
    ocr.append([int(step),long['rows']['tt'][step]['train_ce'],hx(step,'tt'),hx(step,'cpu')])
pre=old['results']['original/none']['same-task']
after=old['results']['OpenVLA/tt']['same-task']
n=pre['tokens'];correct=pre['teacher_forced_top1_correct'];end=hold['results']['OpenVLA-step96/tt']['same-task']
single=read(op/'summary.json')
assert single['status']=='complete' and single['prior16_videos_matching_original']==16
ocount=counts([(first['success'],last['success'])])
extended.append(dict(id='openvla',title='OpenVLA 7B · 행동 토큰 256행 96회',metric='전체 어휘 CE',
    method='3개 LIBERO 훈련 시연의 6프레임·42개 정답 토큰을 반복했습니다. 7B 백본과 나머지 어휘를 고정하고 행동 어휘 256행의 기울기와 SGD를 NPU에서 계산했습니다. 비교 지표는 전체 32,064개 어휘를 분모에 둔 교차엔트로피입니다. 보류 집계는 고정 FP32 로짓을 공통 CPU 판독기에서 누적했습니다.',
    caption='학습에 쓰지 않은 같은 과제 6개 시연·12프레임·84토큰. 보류 입력에는 정답 접두어를 제공했습니다.',
    rows=ocr,conclusion=f"96회 후 학습 CE가 줄었지만 같은 과제의 보류 CE는 {hx('0','tt'):.4f} → {hx('96','tt'):.4f}였습니다. 정답 토큰은 {correct}/{n} → {end['teacher_forced_top1_correct']}/{n}. 같은 시드에서 자기 예측을 다음 입력으로 쓰는 실제 rollout은 {ocount} 성공, {first['steps']} → {last['steps']}스텝이었습니다. 첫 행동부터 달라졌습니다. 96회 가중치로 얻은 궤적의 행동 접두어 595개를 실제 ×8 NPU 행동층에 다시 넣었을 때 CPU가 그 궤적에서 선택한 토큰과 모두 같았습니다.",
    links=[[open_metrics,'프레임·장치별 보류 CE'],['data/openrl/long-train.json','훈련 CE·가중치 변화'],['code/openrl/longer.py','96회 학습 코드'],['data/openrl/npu-rollout96.json','595개 궤적 접두어 장치 대조']]))
row('openvla','OpenVLA 7B','CPU FP32 백본과 NPU 행동 어휘 256행. 단일 지도학습 업데이트에서 동일 배치 CE 6.351371 → 6.174073. 96회 실험은 6프레임을 반복했습니다.',
    f"같은 과제 보류 CE {fmt(pre['full_vocab_token_CE'])} → {fmt(after['full_vocab_token_CE'])} (1회), {fmt(hx('96','tt'))} (96회).",
    f"96회에서 {ocount} 성공. 7B 전체를 NPU로 학습한 결과는 아닙니다.",
    [[open_metrics,'보류 시연'],['data/openrl/rollout-96.json','96회 후 실제 에피소드'],['code/openrl/open_update.py','행동 어휘 학습 코드']])
barriers={'rl4vla':('RL4VLA','PPO actor·critic','원래 SimplerEnv 학습기가 CUDA용 flash_attn 패키지 검사에서 멈췄습니다.'),
    'vla-rft':('VLA-RFT','GRPO actor','월드 모델 워커가 flash_attn.bert_padding 모듈을 불러오지 못했고 대응 월드 모델 가중치도 확보하지 못했습니다.'),
    'rlinf-vla':('RLinf-VLA','GRPO actor','원본 장치 등록기가 Blackhole을 인식하지 못해 Ray 온라인 학습을 시작할 수 없었습니다.')}
for slug,(name,scope,block) in barriers.items():
    r=old['results'][name+'/tt']['same-task']
    row(slug,name,f"{scope} 투영층. 기록 시연 42개 토큰으로 원 손실의 첫 갱신을 대조했습니다. 별도 ×8 실행에서 손실·기울기·SGD를 NPU에 뒀습니다.",
        f"같은 과제 보류 {r['tokens']}개 토큰의 최빈 예측 변화 {r['teacher_forced_top1_changed']}개. 두 과제의 168개 토큰 모두에서 1·2위 로짓 차이가 갱신에 따른 최대 로짓 변화량의 두 배보다 컸습니다.",
        f"공통 LIBERO에서는 학습 전후 모두 {first['steps']}스텝 성공. 무학습 영상과 4개 학습기·4개 장치 조합의 16개 영상이 바이트 단위로 같았고 원래 정책의 574개 실제 접두어에서 한 번 갱신한 헤드 8종의 예측도 같았습니다. "+block,
        [[open_rl,'원 학습기와 FP32 갱신 대조'],[opr,'행동이 유지된 이유'],[old_metrics,'보류 시연·토큰'],['code/openrl/author_probe.py','원 학습기 실행 코드']])
files.append([[oz,'OpenVLA·RL4VLA·VLA-RFT·RLinf-VLA 코드·장치 증거 ZIP'],[open_metrics,'교차엔트로피와 토큰 변화'],['data/openrl/heldout-split.json','시연 분할·태스크']])
# Publish actual files for each selected pair and link every additional recorded episode.
pair('Octo-Small · 두 번 학습하고 성공한 장면','같은 ×8 NPU 추론기·LIBERO 초기 상태 2입니다. 두 훈련 창으로 보정층을 학습하자 원래 정책이 놓친 과제를 성공했습니다.',e/'public/octo-two-before.mp4',e/'public/octo-two-after.mp4','학습 전 · 280스텝 시간 초과','두 번 갱신 후 · 224스텝 성공')
pair('Octo-Small · 128회 학습한 뒤 NPU에서도 실패한 장면','같은 ×8 NPU 추론기·초기 상태 0입니다. 10개 시연을 사용한 이 실험에서 학습 전 성공한 정책이 학습 후에는 물체를 바구니로 옮기지 못했습니다.',e/'public/octo-before.mp4',e/'public/octo-after.mp4','학습 전 · 197스텝 성공','128회 후 · 280스텝 시간 초과')
pair('Octo-Small · LIBERO Object 초기 상태 0','같은 CPU 추론기에서 왼쪽은 원래 정책, 오른쪽은 ×8 NPU에서 잔차층을 128회 학습한 정책입니다.',e/'public/octo-cpu-before.mp4',e/'public/octo-cpu-after.mp4','학습 전 · 197스텝 성공','128회 후 · 280스텝 시간 초과')
pair('GR00T N1.5 · 초기 상태 2','같은 CPU 평가기입니다. 추가 학습에서 제외한 다른 시연에서는 평균 오차가 증가했습니다.',e/'clips/groot-roll-cpu-4.mp4',e/'clips/groot-roll-cpu-5.mp4','학습 전 · 성공','두 번 갱신 후 · 시간 초과')
choices=[p for p in pairs_ad if p['baseline']['success']!=p['post']['success']]
sel=next(p for p in pairs_ad if p['index']==4);i=sel['index']
pair('VLA-Adapter · 초기 상태 '+str(i),'24개 시연으로 학습한 마지막 행동층만 교체하고 같은 CPU 추론기로 평가했습니다.',ad/'clips'/sel['baseline']['clip'],ad/'clips'/sel['post']['clip'],
    '학습 전 · '+str(sel['baseline']['steps'])+'스텝 · '+('성공' if sel['baseline']['success'] else '실패'),
    '256회 후 · '+str(sel['post']['steps'])+'스텝 · '+('성공' if sel['post']['success'] else '실패'))
pair('OpenVLA 7B · LIBERO Spatial 초기 상태 0','같은 FP32 CPU 추론기로 7개 행동 토큰을 차례로 생성했습니다. 실제 시뮬레이터 관측으로 진행한 두 에피소드입니다.',op/'openvla-original.mp4',op/'trained96/openvla-trained96.mp4',
    f"학습 전 · {first['steps']}스텝",'96회 후 · '+str(last['steps'])+'스텝')
pair('HumanVLA · 가구 없는 PhysX 관절 추적','OMOMO 013의 10번째 프레임에서 시작했습니다. 각 영상 왼쪽은 저장한 물리 상태를 렌더링한 결과, 오른쪽은 참조 동작입니다.',rd/'videos/human-motion-initial-cpu-frame10.mp4',rd/'videos/human-motion-tt-cpu-frame10.mp4')
for name in ('RL4VLA','VLA-RFT','RLinf-VLA','OpenVLA'):
    for path in Path('/data/s2/minseok/fp32-nov29/tasks/videos').glob(name+'-*.mp4'):
        copy(path,clips/'openrl')
for sub,paths in [('demo',sorted((demo/'clips').glob('*.mp4'))),('expert',sorted((e/'clips').glob('*.mp4'))),('adapter',sorted((ad/'clips').glob('*.mp4')))]:
    for p in paths:
        if p.with_suffix('.json').is_file(): copy(p,clips/sub)
# Synchronized side-by-side clips for the four original action policy heads.
pairs_manifest=copy(demo/'pairs/manifest.json',data,'four-paired-videos.json')
for item in read(demo/'pairs/manifest.json'):
    film=copy(demo/'pairs'/item['video'],clips/'demo')
    assert hashlib.sha256((out/film).read_bytes()).hexdigest()==item['sha256']
    next(r for r in models if r['id']==item['model'])['links'] += [[film,('CPU' if item['evaluator']=='cpu' else 'NPU')+' 평가 '+str(item.get('updates',2))+'회 상태 '+str(item['initial_state'])+' 전후 영상']]
files.append([[pairs_manifest,'π₀·OFT·Adapter·MergeVLA 전후 동시 재생 영상 원본 해시']])
# Derivative rendered movies may have a different file hash; original comparisons use the per-run traces.
def files_index():
    vl=[]
    for p in sorted(clips.rglob('*.mp4')):
        if p.stat().st_size<1000:raise ValueError(f'unfinished movie {p}')
        vl.append({'video':p.relative_to(out).as_posix(),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    (data/'video-index.json').write_text(json.dumps(vl,indent=2))
files_index()
files.append([['videos.html','전체 전후 영상 목록'],['data/video-index.json','영상 파일 SHA-256']])
order=['pi0','openvla','openvla-oft','humanvla','groot','vla-adapter','mergevla','divla','dexvla','edgevla','smolvla','dreamvla','rl4vla','vla-rft','rlinf-vla','octo']
assert set(order)=={r['id'] for r in models} and len(models)==16
models.sort(key=lambda r:order.index(r['id']))
verdict='VLA-Adapter의 마지막 행동층을 ×8 Blackhole에서 256회 학습하자 같은 CPU 추론기에서 성공이 4/5에서 5/5로 늘었습니다. Octo의 128회 실험은 보류 시연 오차가 20.2% 줄었지만 같은 NPU 추론기에서 성공이 1/3에서 0/3으로 떨어졌습니다.'
robot='동결한 백본에서 행동층을 고치는 연구에는 활용할 수 있습니다. 원 논문처럼 시각·언어 백본, 행동 모델, 온라인 수집기 또는 월드 모델을 함께 바꾸며 학습할 수 있는지는 별도 문제입니다. 보류 손실과 실제 과제 성공을 함께 확인해야 합니다. 여기에 표시한 로봇 성공 횟수는 명시한 한 과제와 소수 시작 상태에서 얻은 값입니다.'
(data/'learning-summary.json').write_text(json.dumps(dict(verdict=verdict,robot=robot,models=models,extended=extended,pairs=pairs,files=files),ensure_ascii=False,indent=2))
