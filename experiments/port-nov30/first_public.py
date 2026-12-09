from pathlib import Path
import json,shutil
D=Path(__file__).resolve().parent
public=Path('/workspace/workspace/outputs/blackhole-vla-training-public/dist')
data=public/'data';code=public/'code';clips=public/'clips'
def put(p,d,n=None):q=d/(n or p.name);shutil.copy2(p,q);return q.relative_to(public).as_posix()
def read(p):return json.loads(p.read_text())
expert=D/'expert/public';s=read(expert/'expert-summary.json')
demo=D/'demo';r=read(demo/'vla-learning-controls.json')
old=read(Path('/workspace/workspace/outputs/vla-web/fp32_snapshot.json'))['models']
openrl=D/'openrl';om=read(openrl/'extended-metrics.json')['results'];scope=read(openrl/'long-train.json')
ef=put(expert/'expert-summary.json',data);raw=put(expert/'expert-raw.json',data);ez=put(expert/'expert-replay.zip',code)
df=put(demo/'vla-learning-controls.json',data);dz=put(demo/'vla-learning-code.zip',code)
of=put(openrl/'extended-metrics.json',data);oz=put(openrl/'openrl-code-evidence.zip',code)
models=[]
for v in old[:17]:
    n=v['slug']
    if n=='act':continue
    texts={'fit':v['scope']+'. '+v['placement'],'test':v['limit'],'roll':'기존 교차 평가 결과는 포팅 범위 표에 있습니다.'}
    li=[['https://blackhole-vla-research-atlas.dla6415.chatgpt.site/fp32#'+n,'교차 평가']]
    if n in r['results']:
        a=r['results'][n]['before_after']['tt']
        texts['test']=f"별도 시연 9개의 행동 손실 {a['held_out_before']:.6f} → {a['held_out_after']:.6f}. {a['held_out_improved']}/9개 궤적 개선."
        li.insert(0,[df,'새 보류 시연'])
    key={'groot':'groot','octo':'octo','dreamvla':'dream','smolvla':'smol'}.get(n)
    if key:
        k=s['two_updates'][key];a=k['fixed_evaluators']['cpu']['new_holdout']
        texts['test']=f"추가 학습에 쓰지 않은 5개 시연·10개 창, 고정 CPU 평가기에서 {a['base']:.6f} → {a['npu_trained']:.6f}. CPU 학습 후 {a['cpu_trained']:.6f}."
        texts['roll']={'groot':'3개 초기 상태에서 학습 전 3/3 → 두 번 추가 학습 후 2/3 성공.','octo':'128회 갱신 시 CPU 고정 추론 결과 2/3 → 0/3 성공.','dreamvla':'같은 초기 상태에서 갱신 전과 후 모두 성공, 151 → 140스텝.','smolvla':'같은 초기 상태에서 갱신 전과 후 모두 250스텝 시간 초과.'}[n]
        li.insert(0,[ef,'학습 전후 실측'])
    if n in ('openvla','rl4vla','rlinf-vla','vla-rft'):
        texts['test']='동일 과제와 다른 과제 각각 6개 보류 시연에서 총 168개 정답 접두어를 평가했습니다. 1회 추가 학습 후 바뀐 최빈 예측 토큰은 0개입니다.'
        li.insert(0,[of,'보류 시연·토큰 결과'])
    if n in ('dexvla','divla','edgevla'):
        p=D/'regression/records'/(('edge' if n=='edgevla' else n)+'-independent.json')
        q=read(p)['heldout'];m='teacher_forced_ce' if n=='edgevla' else 'noise_loss'
        from statistics import mean
        texts['test']=f"훈련에서 제외한 {len(q['tt'])}개 창의 평균 손실 {mean(a[m] for a in q['initial']):.6f} → {mean(a[m] for a in q['tt']):.6f}."
        li.insert(0,[put(p,data),'훈련·보류 오차'])
    if n=='humanvla':
        p=D/'regression/records/human-real-motion.json';li.insert(0,[put(p,data),'관절 목표 오차'])
        texts['test']='추가 학습에서 제외한 OMOMO 동작 013의 185프레임에서 목표 관절 MAE 0.089036 → 0.088141.'
    models.append(dict(id=n,name=v['name'],**texts,links=li))
ext=s['extended_octo']['by_backend'];t=ext['tt']['curve'];c=ext['cpu']['curve']
trials=[dict(id='octo',title='Octo-Small · 행동 보정층 128회',metric='6축 행동 MSE',method='10개 시연·60개 창을 NPU에서 128회 학습하고 별도의 10개 시연·60개 창을 같은 CPU 평가기로 채점했습니다. 백본은 고정했습니다.',caption='팔 6축의 4스텝 예측 MSE',rows=[[int(k),a[0],a[1],c[k][1]] for k,a in t.items()],conclusion='보류 시연 9/10에서 오차가 줄었지만 실제 CPU 추론 성공은 학습 전 2/3, 학습 후 0/3이었습니다. 같은 초기 상태 0에서는 물체를 들어 올리지 못했습니다.',links=[[ef,'수치와 시드별 결과'],[ez,'재현 코드']])]
def val(k,dev):return om['original/none' if k=='0' else 'OpenVLA-step'+k+'/'+dev]['same-task']['full_vocab_token_CE']
trials.append(dict(id='openvla',title='OpenVLA 7B · 행동 어휘층 96회',metric='전체 어휘 CE',method='동결 백본에서 3개 시연·6프레임을 반복 학습했습니다. 같은 과제의 별도 시연 6개에서 84개 정답 토큰을 채점했습니다.',caption='전체 어휘 교차엔트로피',rows=[[int(k),v['train_ce'],val(k,'tt'),val(k,'cpu')] for k,v in scope['rows']['tt'].items()],conclusion='학습 CE는 줄고 같은 과제의 보류 CE는 증가했습니다. 보류 토큰 정답 수는 67/84로 그대로였습니다.',links=[[of,'토큰별 집계'],[oz,'실행 코드']]))
fil=[]
for pre,post,title,desc in [(expert/'octo-cpu-before.mp4',expert/'octo-cpu-after.mp4','Octo-Small · 초기 상태 0','추가 학습 전 197스텝 성공, 128회 후 280스텝 시간 초과. 같은 CPU 추론기입니다.'),(D/'expert/clips/groot-roll-cpu-4.mp4',D/'expert/clips/groot-roll-cpu-5.mp4','GR00T N1.5 · 초기 상태 2','추가 학습 전 159스텝 성공, 두 번 갱신 후 280스텝 시간 초과. 같은 CPU 추론기입니다.')]:
    i=len(fil)+1;fil.append(dict(name=title,description=desc,videos=[[put(pre,clips,f'pair-{i}-before.mp4'),'학습 전'],[put(post,clips,f'pair-{i}-after.mp4'),'NPU 학습 후']]))
import hashlib
(data/'video-index.json').write_text(json.dumps([dict(video=p.relative_to(public).as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(clips.glob('*.mp4'))]))
(data/'learning-summary.json').write_text(json.dumps(dict(verdict='NPU에서 행동층을 학습해 보류 시연 오차를 줄여도 실제 로봇 과제 성공 횟수는 감소할 수 있었습니다. 11월 30일 완료된 비교를 수록했습니다. 추가 초기 상태와 VLA-Adapter 256회 갱신 대조는 진행 중입니다.',robot='포팅한 층에서 목표함수를 최적화할 수 있었습니다. 원래 온라인 학습 진입점과 월드 모델의 재현 범위는 표의 각 모델에서 확인할 수 있습니다.',models=models,extended=trials,pairs=fil,files=[[[ef,'전문가·잔차층 결과'],[ez,'실행 코드']],[ [df,'행동층 보류 결과'],[dz,'실행 코드']],[[of,'OpenVLA·RL 보류 데이터'],[oz,'실행 코드']],[[raw,'전문가별 원시값'],['videos.html','전후 영상 목록']]]),ensure_ascii=False,indent=2))
assert len(models)==16
