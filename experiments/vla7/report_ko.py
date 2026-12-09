from pathlib import Path
import json,csv
p=Path('/workspace/workspace/outputs/vla7')
read=lambda n:json.loads((p/(n+'.json')).read_text())
rep=read('study_results');hw=rep['additional_hardware_evidence']
rows=list(csv.DictReader((p/'results.csv').open(encoding='utf-8-sig')))
spec=['55개 expert·출력 선형층','7B 언어 헤드의 행동 토큰 256행','원본 L1 행동 헤드의 선형층 4개','공개 student의 마지막 actor층, 합성 입력','공개 GGUF에 새 residual 헤드 추가','공개 Object-Pro 행동 헤드의 선형층 242개','전문가 4개를 TATallMask로 병합하고 마지막 층 학습','원본 U-Net 조건부 모듈, 초기화한 U-Net','Stage 1 ScaleDP-L과 초기화한 융합층','Qwen2·비전 인코더와 새 projector, 대체 디코더','원본 action expert','DiT 최종층, 저자 시간 앙상블','데모에 기록된 보상으로 PPO actor·critic 업데이트','데모에 기록된 보상으로 GRPO actor 업데이트','데모에 기록된 보상으로 GRPO actor 업데이트','행동 출력층, seed 0','공개 GGUF에 새 residual 헤드 추가','PushT U-Net 최종 1×1 합성곱','Adroit Hammer 원래 flow 목표로 모든 파라미터 학습']
assert len(spec)==len(rows)==19
fmt=lambda v:format(v,'.5g')
keys=['cpu_train_cpu_eval','cpu_train_tt_eval','tt_train_cpu_eval','tt_train_tt_eval']
def arm(s):
    if s=='not measured':return '미측정'
    txt,n=s.split();return ('성공 ' if txt=='success' else '실패 ')+n
def eprow(z):return ('성공 ' if z['success'] else '실패 ')+str(z['steps'])
doc=['''# Tenstorrent Blackhole에서 로보틱스·VLA 논문을 재현할 수 있는가

2026년 11월 24일 실측. 국내 연구자가 논문의 PyTorch 코드를 가져와 백본, 학습목표, 로봇 시뮬레이터를 바꾸고 폐루프 성공률을 다시 얻는 용도를 기준으로 평가했다.

**주 연구 장비 한 대를 고른다면 Tenstorrent를 권하기 어렵다.** 이미 학습된 정책의 일부 층을 직접 포팅하거나 선택한 정책을 배포하는 연구에는 실제 쓸 수 있다. π₀에서 행동 expert 2억 개 이상의 파라미터를 두 번 업데이트하고 수정한 TTNN 추론 경로로 같은 LIBERO 과제 초기 상태 5개에서 모두 성공했다. ACT 전체 모델에서는 CPU가 역전파와 업데이트를 끝냈고 TT-XLA는 첫 역전파에서 중단됐다. 두 결과가 한 머신에서 함께 관측됐다.

연구 장비는 AMD EPYC 9354P와 Blackhole Galaxy였다. 주 비교는 각 작업에 단일 칩을 할당했다. TTNN은 0.75.0rc10.dev2726+g44d66500520, 전체 ACT의 TT-XLA 경로는 PJRT 1.5.0.dev20260831000501이었다. GR00T는 N1.5, Octo는 Small, “Flow Polic”은 zql-kk/FlowPolicy로 해석했다.

## 교차 평가

C는 CPU, T는 학습 또는 추론 함수에서 아래 지정한 구간을 실제 Blackhole로 옮긴 경로다. 나머지 연산과 시뮬레이터는 호스트에서 동작한다. 첫 문자는 학습 장치, 두 번째 문자는 평가 장치다. 각 모델의 네 조합에서 시작 상태와 관측의 해시를 확인했다. 숫자는 성공 또는 제한 도달까지 환경이 실행한 스텝 수다. 표는 각 모델별 초기 상태 한 개를 비교한다. 주 학습은 같은 체크포인트 또는 같은 무작위 초기값에서 1~2회 업데이트했다. 논문 규모 학습과 전체 벤치마크 점수를 모두 재현한 사례는 0/19다. 주 비교 13개 정책의 52회와 별도의 오프라인 RL 업데이트 3종에 대한 12회는 서로 다른 실험이다.

| 모델 | 실제로 학습한 부분 | C→C | C→T | T→C | T→T | 고정 가중치 오차¹ |
|---|---|---:|---:|---:|---:|---:|''']
for i,r in enumerate(rows):
    src=r['source'].removesuffix('.git');m=r['model']
    rl=m in ('RL4VLA','VLA-RFT','RLinf-VLA')
    metric='0.000843 logit' if rl else fmt(float(r['value']))
    if m=='EdgeVLA':metric+=' logit'
    if m=='Diffusion Policy':metric+=' 픽셀'
    if m=='HumanVLA':metric+=' 합성'
    if m=='DreamVLA':metric+=' 별도 프로토콜'
    doc.append('| '+' | '.join([f'[{m}]({src})',spec[i],*[arm(r[k]) for k in keys],metric])+' |')
doc.append('''
¹ 기본값은 같은 입력·가중치에서의 행동 평균 절대 오차(MAE)다. 로봇별 단위, 차원, 예측 구간은 다르다. LIBERO의 여러 비교는 그리퍼를 뺀 여섯 좌표를 쓴다. OpenVLA 주 비교는 언어 헤드 256행만 교체했다. EdgeVLA는 7개 결정의 argmax가 7/7 일치했다. 세 RL 방법은 동일한 초기 actor의 6시퀀스 × 7토큰을 사용해 42/42 일치했다. DreamVLA의 표 오차는 별도의 3스텝 평가에서 측정했다. 각 셀의 성공률을 모델 간 합산하면 과제와 초기 상태의 차이가 섞인다.

## CPU 성공과 NPU 실패의 원인

- **ACT와 Diffusion Policy**에서 CPU로 학습한 정책과 NPU로 학습한 정책 모두 CPU로 평가하면 성공했고, 같은 가중치를 NPU 경로로 평가하면 실패했다. 학습과 평가 중에서 해당 실패가 따라간 것은 평가 경로다. ACT에서는 seed 0의 최대 보상이 CPU 4와 NPU 2였고, 다른 seed 42에서는 네 조합이 모두 실패했다. PushT에서는 CPU 두 조합이 199스텝에 성공했다. NPU 학습·평가 조합의 최대 겹침은 약 93.62%였고 성공 기준은 95%였다.
- **MergeVLA**는 학습과 평가를 모두 NPU 경로로 수행한 한 조합에서 실패했다. CPU에서 학습한 가중치는 두 평가 경로에서 모두 성공했고 NPU에서 학습한 가중치는 CPU 평가에서 성공했다. 이 실험만으로 특정 연산 하나를 원인으로 지목할 수 없다. 병합하지 않은 Object 전문가는 두 평가 장치에서 모두 157스텝에 성공했다. 단순 평균 병합은 네 조합 모두 실패했다.
- **DreamVLA**는 공개 Object 가중치와 저자의 128픽셀 입력·매 스텝 앙상블·5회 초기 안정화 절차에서 네 조합이 모두 성공했다. 다른 256픽셀·3스텝 프로토콜에서는 네 조합이 전부 280스텝에 실패했다. 관측·행동 시간 정렬과 초기화가 장치 비교에 영향을 준다는 실제 사례다. 여러 조건을 함께 바꿨으므로 개별 요인의 효과는 분리하지 못했다.
- **EdgeVLA**의 저자 체크포인트 주소는 HTTP 404와 S3 NoSuchBucket을 반환했다. 원래 predict_action은 Qwen2TokenizerFast를 거부했다. 시드가 같은 projector와 행동 토큰 디코더를 구현한 뒤 네 조합에서 실제 LIBERO Object를 끝까지 실행했지만 모두 실패했다. 이 결과로 저자 체크포인트의 성능은 판단할 수 없다.
- **HumanVLA**는 공개 student의 출력층을 합성 2×28 입력에서 측정했다. 공식 Isaac Gym Preview 4와 Python 3.8을 설치하고 CPU PhysX와 저자 평가를 모두 시도했다. NVIDIA 드라이버 라이브러리 libcuda.so.1이 없어 gym 플러그인 로딩에서 중단됐다. 저자 HSSD 물체 메시의 실제 파일 요청도 HTTP 401을 반환했다. **Diffusion-VLA와 DexVLA**는 저자의 양팔 로봇 HDF5에서 학습 단계를 수행했다. 같은 카메라·로봇 작업대를 확보하지 못해 실제 성공률은 미측정이다. [HumanVLA](https://github.com/AllenXuuu/HumanVLA) · [DiVLA](https://diffusion-vla.github.io/) · [DexVLA](https://github.com/midea-ai/DexVLA)

## 전체 모델 코드 경로

- **π₀**의 TTNN 포트는 Blackhole에서 원본 그대로 실행할 때 타일 shard 높이 512와 필요한 높이 544가 맞지 않았다. QKV 메모리 배치를 바꾸고 실제 rollout의 텍스트 뒤에 마스킹된 패딩을 추가했다. 공식 두 카메라·10회 denoising 테스트는 50×32 원시 출력 전체에서 PCC 0.998173, MAE 0.04911이었다. 공개 체크포인트의 실제 LIBERO 입력 32스텝 × 팔 6축에서는 MAE 0.006917, 최대 0.04251이었다. 같은 공개 초기 가중치에서 Tenstorrent의 PyTorch 기준 구현은 146스텝, 공식 TTNN 경로는 137스텝에 성공했다. 55개 층을 각각 CPU와 TT 경로에서 업데이트한 뒤 CPU 학습·평가 5/5, TT 학습·TTNN 평가 5/5였다. 다른 네이티브 학습 스택으로 옮기는 데 드는 비용이나 다른 과제로의 일반화는 측정하지 않았다. [Tenstorrent π₀ 소스](https://github.com/tenstorrent/tt-metal/tree/main/models/experimental/pi0)
- **SmolVLA**의 공개 체크포인트로 공식 TTNN 예제의 PCC는 denoising 1회 0.9987, 5회 0.9880이었다. 로컬에서 LIBERO로 이미 1,000스텝 학습한 가중치를 그 공식 포트에 넣었을 때는 실제 환경 행동 MAE가 0.06491, 최대 0.25052였다. 같은 초기 상태에서 CPU와 TTNN 모두 250스텝에 실패했다. 상관계수, 점별 오차, 실제 성공률은 서로 다른 측정이다.
- **ACT 전체 51,613,582개 파라미터**를 동일한 명시적 잠재 노이즈로 업데이트할 때 CPU 검증 손실은 0.05964에서 0.05757로 감소했다. TT-XLA에서는 검증 손실이 무한대였고 첫 backward에서 PyTorch autograd의 device_ready_queues_ 오류가 발생했다. LayerNorm 20개를 CPU에서 수행하니 검증 손실은 0.05877로 유한해졌으나 첫 backward 오류가 남았다. 단일 autograd 스레드에서는 하위 컴파일러의 INTERNAL 13이 발생했다. 추론은 공개 가중치·초기 상태 4개에서 원래 TT-XLA가 비유한 행동으로 4건 모두 중단됐고 LayerNorm 이동 후 3/4 성공했다. 테스트한 PJRT wheel이 지정한 PyTorch와 torch-xla 버전을 사용했다. [TT-XLA 배포](https://github.com/tenstorrent/tt-xla/releases)
''')
o=hw['official_openvla_port'];c=o['original_hf_cpu']; vs=o['ttnn_variants']
doc.append('### OpenVLA 7B의 체크포인트 전체를 옮겼을 때\n')
doc.append('공개 Spatial 체크포인트의 네 가중치 파일 전체와 982개 키를 로드했다. 원본 Hugging Face CPU 모델에서 얻은 행동과 비교했다. 토큰 정렬 수정 이후에는 텍스트 토큰과 BF16 이미지 텐서의 SHA-256도 양쪽이 일치했다. 네이티브 경로에서 첫 prefill 토큰을 버리는 문제와 Q/K 가중치의 회전 위치 임베딩 배치를 각각 점검했다.\n')
doc.append('| 경로 | 같은 입력의 팔 6축 MAE | 일치 행동 토큰 | 같은 Spatial 초기 상태 |\n|---|---:|---:|---|')
doc.append('| 원본 Hugging Face CPU | 기준 | 기준 | '+(eprow(c) if 'success' in c else '미측정')+' |')
for n,label in [('ropefix_fast','모드와 prefill 회전 텐서 수정'),('tokenfix_fast','첫 행동 토큰 정렬 추가'),('qkfix','Q/K 레이아웃 변환 추가'),('cachedreset','같은 0 텐서를 재사용해 KV 초기화'),('hfmatched','순정 CPU와 transformers·tokenizers 버전 통일'),('bf16','1칩에 전체 BF16 decoder 설정 적용'),('dual','2칩 공식 정밀도 설정')]:
 if n not in vs:continue
 z=vs[n]
 tok=str(z['tokens_equal_unmodified_hf_cpu'])+'/7' if 'tokens_equal_unmodified_hf_cpu' in z else '미측정'
 doc.append('| '+label+' | '+(fmt(z['mae6_compared_to_unmodified_hf_cpu']) if 'mae6_compared_to_unmodified_hf_cpu' in z else '미측정')+' | '+tok+' | '+(eprow(z) if 'success' in z else '완료 기록 없음')+' |')
doc.append('\n단일 칩의 전체 BF16 설정은 해당 연산의 코어당 L1 요구량이 2,114,560바이트여서 1,572,864바이트 제한을 넘었다. 두 칩의 BF16 attention 설정은 선택한 장치 쌍에서 모델 로딩 중 950초 제한에 도달했다. 두 칩의 행동이나 성능은 측정하지 못했다.')
doc.append('\n위 표는 재학습 전 공개 가중치를 비교한다. 주 비교의 0 MAE는 같은 모델의 행동 토큰 행만 NPU로 보낸 한 입력에서 나온 값이다. 결과 파일의 전체 모델 비교는 순정 CPU 기준으로 다시 계산했다. [Tenstorrent OpenVLA 소스](https://github.com/tenstorrent/tt-metal/tree/main/models/experimental/openvla)\n')
doc.append('## 업데이트 횟수를 늘린 학습\n')
if 'act_fresh_head_40_episode_training' in hw:
 a=hw['act_fresh_head_40_episode_training']
 doc.append('**ACT**는 공개 Transfer Cube 시연 50개에서 40개를 학습, 10개를 검증에 사용했다. 이미 학습된 백본을 고정한 뒤 원래 출력층을 버리고 새로 초기화한 7,182개 파라미터를 실제 시연 행동에 맞췄다. 배치 512, AdamW, 학습률 0.001, 동일한 미니배치 순서로 1,200회 업데이트했다. 검증 L1은 CPU에서 0.95038→0.03865, TT 경로에서 0.95009→0.03894였다.\n')
 by={}
 for z in a.get('rollouts',[])+hw.get('act_untrained_extra',{}).get('rollouts',[]):by.setdefault((z['train'],z['eval']),[]).append(z)
 doc.append('| 학습 | 평가 | ALOHA 성공/실행 | 초기 상태별 스텝 |\n|---|---|---:|---|')
 for (tr,ev),zz in by.items():
  doc.append('| '+tr+' | '+ev+' | '+str(sum(z['success'] for z in zz))+'/'+str(len(zz))+' | '+', '.join('seed '+str(z['seed'])+' '+eprow(z) for z in zz)+' |')
 doc.append('\n새 출력층은 학습 전과 후에 같은 초기 상태로 평가했다. 새 출력층 실험은 후방분포를 학습하는 ACT 전체 CVAE 실험과 독립적이다. [50개 시연](https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human)\n')
if 'act_device_optimizer_verified' in hw:
 z=hw['act_device_optimizer_verified']
 doc.append('추가 실험에서는 7,182개 출력 파라미터, L1 그래디언트, AdamW의 두 모멘트와 파라미터 업데이트까지 모두 TTNN 장치에 유지하도록 별도 구현했다. 고정된 CPU 백본과 같은 미니배치를 사용했다. 완료한 업데이트는 '+str(z['completed_updates'])+'회였다.')
 if z['completed_updates']:
  key=str(z['completed_updates']);doc.append('장치에 저장된 가중치를 읽어 같은 검증 시연에서 계산한 L1은 '+fmt(z['validation_l1'][key])+'였다.')
 if 'error' in z:doc.append('이 실행에서 관측한 오류는 '+z['error'][:150]+'였다.')
 if 'act_device_trained_rollout' in hw:
  zz=hw['act_device_trained_rollout']['rollouts']
  doc.append('이 가중치의 ALOHA 결과는 '+', '.join(r['eval']+' seed '+str(r['seed'])+' '+eprow(r) for r in zz)+'였다.\n')
if all((p/(n+'.json')).exists() for n in ('flow_extended_cpu','flow_extended_tt','flow_extended_rollout')):
 b=[read('flow_extended_'+k) for k in ('cpu','tt')]
 assert b[0]['window_schedule_sha256']==b[1]['window_schedule_sha256']
 d=read('flow_extended_rollout')
 assert len(d['rollouts'])==4 and len({r['initial_sha256'] for r in d['rollouts']})==1
 losses=[z['validation_l1_or_original_flow_loss'] for z in b]
 doc.append('**FlowPolicy**는 무작위 초기화한 255,757,787개 파라미터 전체를 원래 flow 손실로 다시 학습했다. 9개 시연에서 4개 window씩 128회 업데이트하고 분리한 한 시연에서 20개 window로 검증했다. 검증 손실은 CPU '+fmt(losses[0]['0'])+'→'+fmt(losses[0]['128'])+', TT 경로 '+fmt(losses[1]['0'])+'→'+fmt(losses[1]['128'])+'였다. Hammer의 동일 초기 상태에서는 '+', '.join(r['train']+'→'+r['eval']+' '+eprow(r) for r in d['rollouts'])+'였다. 선형층의 순·역전파를 TTNN으로 보냈고 합성곱 및 AdamW는 CPU에 남겼다. 저자 설정은 3,000 epoch, EMA와 다른 배치 크기를 사용한다. [FlowPolicy 원본](https://github.com/zql-kk/FlowPolicy)\n')
doc.append('## RL 학습과 월드 모델\n')
doc.append('RL4VLA, VLA-RFT, RLinf-VLA는 모델 가중치 하나의 이름이 아니라 학습 프레임워크다. 원래 온라인 실행 경로를 직접 시도했다. RL4VLA는 CUDA 장치 지정과 FlashAttention 의존성이 있었고, VLA-RFT의 저자 실행 파일은 dlimp, 월드 모델 워커는 flash_attn에서 중단됐다. 저자 저장소에서 사전학습 월드 모델 공개는 미완료 항목이다. RLinf는 Ray 워커가 이 장치를 인식하지 못해 가중치 로드 전에 멈췄다. 따라서 환경에서 데이터를 다시 수집해 원래 정책을 여러 차례 업데이트하는 세 논문의 폐루프 학습 성공률은 미측정이다. [RL4VLA](https://github.com/gen-robot/RL4VLA) · [VLA-RFT](https://github.com/EmbodiedAI-WebLab/VLA-RFT) · [RLinf](https://github.com/RLinf/RLinf)\n')
doc.append('공통 OpenVLA 정책에 대해서는 실제 LIBERO 시연 3개의 보상과 6개 행동 시퀀스를 사용해 원본 PPO/GRPO 손실 한 번을 CPU와 하이브리드 경로에서 계산했다. RL4VLA의 gradient norm은 75.155와 74.980, 두 GRPO 경로는 8.647과 8.637이었다. 업데이트 후 actor 가중치의 최대 장치 간 차이는 세 방법 모두 7.45×10⁻⁹였다.\n')
if 'rl_offline_heads_in_libero' in hw:
 doc.append('각 업데이트 결과를 실제 OpenVLA 7B에 복원하고 새로운 LIBERO Spatial 환경에서 평가했다. 세 방법 모두 이 실험에서는 같은 기반 정책과 오프라인 배치를 썼다. 별도 환경을 실행했고, 입력 해시와 행동 7개 토큰의 greedy argmax가 모두 일치할 때만 백본 계산을 공유했다.\n')
 doc.append('| 오프라인 손실 | C→C | C→T | T→C | T→T |\n|---|---:|---:|---:|---:|')
 for name in ('RL4VLA','VLA-RFT','RLinf-VLA'):
  zz={(r['train'],r['eval']):r for r in hw['rl_offline_heads_in_libero'] if r['method']==name}
  doc.append('| '+name+' | '+' | '.join(eprow(zz[tuple(k)]) for k in rep['train_eval_order'])+' |')
doc.append('''
직접 실행한 Hopper SAC는 320프레임에 53번 업데이트했고 10.49 프레임/초, 평가 에피소드 한 개의 보상은 70.07이었다. 소형 TD-MPC2 3-transition 월드 모델에서는 첫 업데이트 뒤 CPU 비유한 가중치 0/9,056개, TT-XLA 9,056/9,056개였다. 동일 블록을 수동 TTNN 하이브리드로 구성하면 네 번의 손실이 CPU 0.055698→0.043754, TT 0.055700→0.043759였다. Hopper의 장기 수렴과 TD-MPC2의 실제 계획 성능은 측정하지 않았다.

## 저장소와 에이전트 스킬

Tenstorrent GitHub 공개 저장소 163개의 메타데이터, README와 전체 기본 브랜치 파일 트리를 조사했다. 872,203개 경로에서 관련 구현을 찾고 선택한 모델의 실제 소스를 열어 포팅했다. changh95의 Hugging Face 계정은 공개 모델 저장소 52개, 데이터셋과 Space 각각 0개였다. 총 파일 항목 15,242개 중 소스·문서·설정 13,262개 경로, 중복 제거 6,895개 텍스트 객체를 스캔했다. 163개 저장소의 파일 전부를 빌드하거나 HF의 모든 대형 가중치를 실행한 조사는 아니다. [Tenstorrent GitHub](https://github.com/orgs/tenstorrent/repositories) · [changh95 Hugging Face](https://huggingface.co/changh95)

공개 π₀.₅, VLA-JEPA 등은 추론 구현과 재현 예시를 제공한다. π₀.₅와 요청한 π₀를 별도로 취급했다. changh95의 VLA-JEPA는 네 LIBERO suite에서 각 한 에피소드씩 실행해 3/4 성공했고, 동일한 Goal 에피소드는 CPU 167스텝 성공, NPU 300스텝 실패였다. [changh95 모델 목록](https://huggingface.co/changh95/vla-jepa-base-p150)

Codex에서 Tenstorrent의 장치 사용·정밀도·코드 검토 스킬을 적용했다. 스킬 저장소 자체 테스트는 162개 통과, 1개 건너뜀이다. 이 수치는 포팅된 모델의 성공률에 포함하지 않았다. 별도 Claude Code 세션의 작업 시간이나 수율은 측정하지 않았다. 실제 포팅에서는 전문가 판단으로 타일 배치, 패딩, 첫 토큰 순서, Q/K 레이아웃을 바꾸고 동작 차이를 다시 측정해야 했다. [Tenstorrent Skills](https://github.com/tenstorrent/skills)

## 장치 선택에 대한 판단

공개 가중치에서 백본을 고정하고 특정 층을 바꾸거나, 제한된 정책의 추론을 최적화하는 연구에는 사용할 근거가 있다. 원 논문 학습 루프를 유지한 채 수시로 모델과 환경을 교체해야 하는 연구에는 CPU 기준 실험과 모델별 디버깅 환경이 추가로 필요하다. 이번 실험에서 시뮬레이터는 CPU에서 실행했다. Isaac Gym, FlashAttention, FSDP·Ray 워커, 월드 모델 자산과 기기 역전파는 각각 별도로 해결해야 한다. 특정 Blackhole, 런타임과 초기 상태에서 관측한 차이를 다른 하드웨어 세대나 벤치마크 전체로 일반화하지 않았다.

원시 기록, 체크포인트 해시, 실험 코드 및 패치, 장치 오류와 저장소 목록은 같은 디렉터리의 evidence.zip에 있다. results.csv는 19개 주 비교, study_results.json은 초기 상태 해시와 추가 대조군을 제공한다.
''')
# Refer to the exact upstream origin captured by the study for the RL recipe.
vla_rft=next(r['source'].removesuffix('.git') for r in rows if r['model']=='VLA-RFT')
(p/'report.ko.md').write_text('\n'.join(doc).replace('https://github.com/EmbodiedAI-WebLab/VLA-RFT',vla_rft),encoding='utf-8')
