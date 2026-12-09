"""Assemble public per-model records from the measured CPU, untouched-NPU and authored-port controls."""
from pathlib import Path
import json,shutil,hashlib,subprocess
from zipfile import ZipFile,ZIP_DEFLATED
D=Path(__file__).resolve().parent
S=Path('/workspace/workspace/outputs/blackhole-vla-training-public');out=S/'dist';data=out/'data/native';code=out/'code/native';movies=out/'clips/native'
for p in [data,code,movies]:p.mkdir(parents=True,exist_ok=True)
def read(p):return json.loads(p.read_text())
def cp(src,dst):shutil.copyfile(src,dst);return dst.relative_to(out).as_posix()
def num(x):return f'{x:.7g}' if isinstance(x,(float,int)) else str(x)
rows={}
def add(id,name,scope,cpu,stock,port,note,raw,source):
 j=dict(id=id,name=name,scope=scope,cpu=cpu,native=stock,port=port,note=note,source=source,evidence='data/native/'+id+'.json')
 rows[id]=j;(data/(id+'.json')).write_text(json.dumps(raw,indent=2,ensure_ascii=False))
kern=D.parent/'device-only-kernels/public'
raw=read(kern/'native-vs-skill.json');kzip=cp(kern/'native-vs-skill-replay.zip',code/'conv-and-act.zip')
q=raw['ACT'];v=q['full']['values']
add('act','ACT','공개 ALOHA 체크포인트 전체 모델 첫 손실과 1×1 투영층 역전파. 동일 배치·잠재 잡음·가중치.',f"유한 손실 {num(v['cpu_original']['loss'])}. 투영층 가중치 기울기 262,144개 전부 유한.",'첫 KL·총손실 ∞. 원래 합성곱의 가중치 역전파도 커널 생성에서 중단.',f"LayerNorm 20개를 교체한 첫 손실 {num(v['npu_port_all_norm']['loss'])}. 투영층의 패치 기반 기울기도 262,144개 유한.",'훈련 커널을 고쳐도 ALOHA 평가는 두 장치 모두 300스텝 실패. 전체 모델 실험의 행렬 엔진은 TF32 허용.',q,kzip)
for n,i,scope,result in [('Diffusion Policy','diffusion-policy','PushT 최종 Conv1d. 실제 시연으로 두 번 갱신. 나머지 U-Net은 CPU.','같은 가중치·시드에서 원본 CPU와 혼합 포트 모두 199스텝 성공, 보상 1.'),('FlowPolicy','flowpolicy','Adroit Hammer 최종 Conv1d. 실제 입력과 원래 손실로 두 번 갱신. 나머지 모델은 CPU.','시드 42·43에서 CPU와 혼합 포트 모두 0/2. 최종 행동의 최대차는 1.43×10⁻⁶.')]:
 q=raw[n];err=q['training']['port_vs_original']['updated_weights']['max_abs'];nerr=max(q['native_head_only']['forward_max_abs_vs_cpu'])
 add(i,n,scope,'원래 Conv1d로 순전파·가중치 역전파·갱신 완료.',f'순전파 최대차 {num(nerr)}. 동일 Conv1d 역전파는 중단. 별도 단일 스레드 역전파에서 TTNN 인덱스 버퍼 요구 132B, 허용 64B.',f'입력을 펼쳐 FP32 곱·합으로 계산한 포트는 역전파와 갱신 완료. 최종 가중치의 CPU 최대차 {num(err)}.',result,q,kzip)
for p in (kern/'movies').glob('*.mp4'):cp(p,movies/p.name)
cp(kern/'paired-movies.json',data/'physics-movies.json')
rl=D/'rl';a=read(rl/'comparison.json');rzip=cp(rl/'evidence.zip',code/'ppo-openvla.zip')
for name,i in [('MAPush','mapush'),('decPLM','decplm'),('OpenVLA','openvla'),('RL4VLA','rl4vla'),('VLA-RFT','vla-rft'),('RLinf-VLA','rlinf-vla')]:
 q=a['models'][name];fits=q['fit']
 if name in ('MAPush','decPLM'):
  c,n,p=[fits[x]['loss'] for x in ['cpu','stock','guided']]
  scope=('상위 PPO, 동일 CPU PhysX 전이 256개.' if name=='MAPush' else '두 로봇 PPO, 동일 CPU PhysX 전이 48개.')+' 원 가중치와 Adam 상태로 1회 갱신.'
  detail=('같은 NPU 학습 가중치로 상위 정책 시드 2026 슬롯 1에서 CPU 7,524스텝 성공, 포트 8,002스텝 시간 초과.' if name=='MAPush' else '같은 CPU 학습 가중치, 시드 42102에서 CPU 평가만 끝까지 들기·이동 기준 통과. 자체 성공 기준.')
 else:
  c=fits['cpu']['loss_before'];n=fits['stock']['loss_before'];g=fits['guided'];p=g['ce_before'] if name=='OpenVLA' else g['loss_f32']
  scope={'OpenVLA':'7B 백본에서 얻은 실제 특징. 어휘 32,064개 CE, 행동 토큰 256행의 첫 갱신.','RL4VLA':'실제 OpenVLA 특징·42토큰. 저자 PPO의 오프라인 actor·critic 첫 갱신.','VLA-RFT':'실제 OpenVLA 특징·42토큰. 저자 GRPO 손실의 오프라인 첫 갱신.','RLinf-VLA':'실제 OpenVLA 특징·42토큰. 저자 GRPO 손실의 오프라인 첫 갱신.'}[name]
  detail={'OpenVLA':'별도 원본 75.41억 파라미터 FP32 predict_action은 CPU에서 7축 반환. NPU inference_mode는 버전 카운터에서, no_grad는 첫 토큰 생성 중 연속 DRAM 할당에서 중단. 이 행의 포트 갱신 범위는 행동 어휘층.','RL4VLA':'CPU 기준의 이전 정책 로그 확률을 고정. 새 장치에서 뽑은 42개 logp가 달라짐. 원 온라인 학습기는 CUDA용 flash_attn 검사에서 중단.','VLA-RFT':'월드 모델을 포함한 원 온라인 학습기는 flash_attn.bert_padding과 가중치가 필요. 같은 로그 확률에서 gather만 NPU로 옮겨도 최대차 31.625.','RLinf-VLA':'원래 장치 탐지기가 Blackhole을 등록하지 못해 Ray 온라인 워커가 시작되지 않음. 이 숫자는 오프라인 actor 손실.'}[name]
 add(i,name,scope,'갱신 전 손실 '+num(c),'갱신 전 손실 '+num(n),'갱신 전 손실 '+num(p),detail,q,rzip)
cp(rl/'logsoftmax-split.json',data/'gather.json')
if (rl/'whole-openvla-stock-no-grad.json').exists():cp(rl/'whole-openvla-stock-no-grad.json',data/'openvla-full-stock.json')
pol=D/'policies';pzip=cp(pol/'replay.zip',code/'eight-policies.zip');praw=read(pol/'summary.json')
names={'humanvla':'HumanVLA','divla':'Diffusion-VLA','dexvla':'DexVLA','edgevla':'EdgeVLA','groot':'GR00T N1.5','dreamvla':'DreamVLA','smolvla':'SmolVLA','octo':'Octo'}
notes={'humanvla':'OMOMO 실제 관절 입력. 원래 카메라·가구 이동 과제는 검증하지 못함.','divla':'공개 훈련 저장소의 DiVLA U-Net. 완성된 정책 가중치와 저자 실물 작업대를 확보하지 못함.','dexvla':'공개 Stage 1에 없는 최종층은 초기화. 저자의 Stage 3 정책 성공률은 미측정.','edgevla':'공개 가중치·토크나이저 제약으로 재구성한 투영층. 대체 디코더 검증 84토큰의 정답은 갱신 전후 모두 0.','dreamvla':'공개 LIBERO 체크포인트 DiT 출력층. 같은 초기 상태에서 학습 전후 모두 성공.','groot':'저자의 카테고리 선택 선형층, embodiment 31. GGUF에서 수집한 입력으로 양 경로를 동일하게 비교.','smolvla':'첫 행동 전문가 블록. 같은 가중치 비교. 별도 117개 선형층 전문가 실험에서 전후 모두 시간 초과.'}
for q in praw['rows']:
 i=q['id'];c,n,p=q['cpu'],q['native'],q['port']
 if i=='octo':
  scope='저자의 JAX/Flax ScoreActor 전체 3개 잔차 블록, 동일 LIBERO 특징·노이즈. 원본은 모든 블록 기울기, 포트의 갱신 범위는 마지막 선형층.'
  full=q.get('full',{})
  detail='시각·언어 Transformer를 포함한 전체 JAX 경로는 아래 별도 결과에 표시했습니다.'
  add(i,names[i],scope,'확산 손실 '+num(c['loss']),'확산 손실 '+num(n['loss']),'확산 손실 '+num(p['loss']),detail,q,pzip)
 else:
  v=n['against_original_forward'];w=p['against_original_forward']
  shape='×'.join(str(v) for v in c['logical_shape'])
  note=notes[i]+' 같은 층의 순전파·실제 손실 기울기·SGD 비교.'
  add(i,names[i],q['module']+' · '+shape, '원본 층 출력 기준값. 가중치 기울기 계산 완료.', '실행 완료. 출력 최대 절대차 '+num(v['max']), '실행 완료. 출력 최대 절대차 '+num(w['max']),note,q,pzip)
heads=D/'heads';hzip='code/native/three-heads.zip';fixed=read(heads/'fixed.json')
realroll=read(heads/'adapter-episode-comparison.json')
for p in [heads/'adapter-threeway.mp4',*(heads/'clips').glob('threeway*.mp4')]:cp(p,movies/p.name)
for n,i,label in [('adapter_torch','vla-adapter','VLA-Adapter'),('oft_torch','openvla-oft','OpenVLA-OFT'),('merge_tall','mergevla','MergeVLA')]:
 q=fixed[n];wide={arm:read(heads/(n+'-'+arm+'.json')) for arm in ('author-cpu','native-tt','skill-tt')}
 wp={arm:read(f) for arm in ('author-cpu','native-tt','skill-tt') if (f:=heads/(n+'-policy-'+arm+'.json')).is_file()}
 data_out=dict(last_projection=q,complete_action_head=wide,complete_policy=wp)
 if i=='vla-adapter':data_out['rollout']=realroll
 note='행동 헤드 전체를 올린 별도 L1 대조는 CPU '+num(wide['author-cpu']['loss'])+', 원본 NPU '+num(wide['native-tt']['loss'])+', 최종층만 NPU에 둔 혼합 포트 '+num(wide['skill-tt']['loss'])+'.'
 if i=='vla-adapter':note+=' 별도 96회 가중치·초기 상태 0에서 원본 CPU와 원본층 NPU는 성공, 포트는 실패.'
 if i=='mergevla':note+=' 전체 정책은 4개 전문가를 고정 병합한 조건.'
 v=q['native-tt'];w=q['skill-tt']
 add(i,label,'동일한 마지막 행동 투영층, 실제 LIBERO 시연, L1·역전파·SGD. 입력 '+ '×'.join(str(x) for x in v['shape'])+'.','원본 선형층 L1 '+num(q['native-cpu']['loss']),'원본층 L1 '+num(v['loss'])+' · 출력 최대차 '+num(v['vs_cpu_max']['output']),'포팅층 L1 '+num(w['loss'])+' · 출력 최대차 '+num(w['vs_cpu_max']['output']),note,data_out,hzip)
o=D/'openpi';o_raw={p.stem:read(p) for p in o.glob('*.json') if p.name.startswith(('jax-','graph-native-','proj-','strict-readout')) and isinstance(read(p),dict)}
add('pi0','π₀','공식 pi0_libero JAX. 전체 32.38억 파라미터 손실, 같은 실제 특징에서 최종 1024→32 투영층 갱신을 별도로 대조.','원래 JAX 전체 손실 '+num(o_raw['jax-cpu']['loss'])+' · 최종층 '+num(o_raw['proj-cpu']['loss']), '원형 전체 그래프 TT 컴파일 '+('완료' if o_raw['graph-native-tt']['stage']=='complete' else '오류')+' · 최종층 JAX '+num(o_raw['proj-native-tt']['loss']), 'FP32 JAX 쌍별 합산 최종층 손실 '+num(o_raw['proj-ported-tt']['loss'])+('. 별도 HiFi4 TT-XLA 포트 '+num(o_raw['strict-readout']['loss']) if 'strict-readout' in o_raw else ''),'원 저자 BF16 백본과 실제 시연, 최종층 FP32. JAX 0.5.3으로 내보낸 동일 전체 그래프는 JAX 0.7.1 CPU에서 실행. 소프트웨어 버전·전체 모델과 마지막 층의 범위를 구분했습니다.',o_raw,'code/native/openpi.zip')
order=['pi0','openvla','openvla-oft','humanvla','groot','vla-adapter','mergevla','divla','dexvla','edgevla','smolvla','dreamvla','rl4vla','vla-rft','rlinf-vla','act','octo','diffusion-policy','flowpolicy','mapush','decplm']
assert set(rows)==set(order) and len(rows)==21
(data/'matrix.json').write_text(json.dumps([rows[i] for i in order],ensure_ascii=False,indent=2))

# Attach full-entry diagnostics separately from same-placement layer controls.
orig=read(D/'origin-checks/origin-checks.json');cp(D/'origin-checks/origin-checks.json',data/'origins.json');cp(D/'origin-checks/origin-checks.zip',code/'origins.zip')
for f in ['full_open.py','native_rl.py','ppo_update.py','gather_reproducer.py']:
 cp(rl/f,code/f)
for f in ['author_cpu.py','author_entry.py']:
 cp(D/'origin-checks'/f,code/f)
with ZipFile(code/'conv-and-act.zip') as z:
 print('Kernel code', [n for n in z.namelist() if n.endswith('.py')])
 for name in z.namelist():
  if name.endswith('.py') and name.split('/')[-1] in ('act_native.py','conv_native.py','native_head.py','act.py','act_full.py','replay.py'):
   (code/name.split('/')[-1]).write_bytes(z.read(name))
more={'humanvla':'공식 학생 정책은 399/399 상태 텐서를 로드. 저자 영상 15프레임과 지시문으로 CPU 행동 420/420개가 유한. 관절 상태는 고정했으며 실제 HITR 가구 이동은 미검증.',
'edgevla':'K-Scale 원본 predict_action은 CPU에서도 Qwen 토크나이저를 거부. 저자의 가중치 링크는 HTTP 404. 표는 초기화한 투영층과 실제 이미지 특징의 비교.',
'divla':'저자 공식 공동 저장소의 전체 모델을 실제 3카메라 입력으로 호출하자 명시적 .to("cuda")에서 CPU도 중단. 별도 U-Net은 CPU 순수 FP32에서 dtype 충돌, BF16 혼합 정밀도 손실 1.132689.',
'dexvla':'같은 공식 전체 진입점이 .to("cuda")에서 CPU도 중단. 공개 Stage 1-L 행동 헤드의 12개 키가 비어 최종층은 초기화. CPU 혼합 정밀도 헤드 손실 1.076818. WorldEval·RoboTwin용 별도 완성 체크포인트는 존재.',
'smolvla':'전체 정책의 원본 NPU 호출과 마스크 누적합 수정 후 한 단계 학습은 아래 전체 경로 표에서 비교했습니다.',
'pi0':'원본 백본은 BF16, 최종층은 FP32. 전체 그래프의 난수 분할 stablehlo.while을 TTIR로 변환할 때 중단. 체크포인트·그래프 SHA와 소프트웨어 버전 차이를 공개했습니다.',
'mapush':'별도 중간 정책에서 학습 장치만 바꾸고 같은 CPU로 300개 초기 상태를 평가하면 CPU 학습 169/300, NPU 학습 163/300. CPU만 성공 16개, NPU만 성공 10개. 상위 정책의 동일 가중치 대조도 별도 제공.'}
rows['pi0']['port']='최종층 JAX 쌍별 합산 손실 '+num(o_raw['proj-ported-tt']['loss'])+'. 패딩·FP32 합산 포트 '+num(read(o/'padded-readout.json')['loss'])+' · 갱신 가중치 CPU 최대차 0.'
for n,msg in more.items():rows[n]['note']=msg
for rr in rows.values():
 rid=rr['id'];q=read(data/(rid+'.json'))
 if rid in orig['models']:q['original_source_audit']=orig['models'][rid]
 if rid=='pi0':q['padded-readout']=read(o/'padded-readout.json');q['tt_compiler']=read(data/'pi0-compiler.json');q['unblocked_shapes']='strict_readout.py first failed MeshBuffer size assertion; padded_readout.py completed.'
 if rid in ['openvla-oft','mergevla','vla-adapter']:
  q['tt_compiler']=read(data/(rid+'-compiler.json'))
  wp=q['complete_policy'];a=wp['author-cpu'];b=wp['skill-tt']
  assert a['head_sha256']==b['head_sha256']==wp['native-tt']['head_sha256'] and a['observation_sha256']==b['observation_sha256']==wp['native-tt']['observation_sha256']
  q['full_action_max_error_vs_cpu']=max(abs(x-y) for ar,br in zip(a['action'],b['action']) for x,y in zip(ar,br))
 if rid=='groot' and (D/'groot-full/summary.json').exists():q['original_full_entry']=read(D/'groot-full/summary.json')
 # All browser-facing JSON follows RFC 8259, including intentional infinite ACT losses.
 def clean(x):
  import math
  if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
  if isinstance(x,list):return [clean(v) for v in x]
  if isinstance(x,float) and not math.isfinite(x):return str(x)
  return x
 (data/(rid+'.json')).write_text(json.dumps(clean(q),ensure_ascii=False,indent=2,allow_nan=False))
(data/'matrix.json').write_text(json.dumps([rows[i] for i in order],ensure_ascii=False,indent=2))
