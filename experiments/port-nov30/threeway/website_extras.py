"""Integrate the additional whole-policy controls into the measured matrix."""
import json,shutil
from pathlib import Path
src=Path(__file__).parent
dist=Path('/workspace/workspace/outputs/blackhole-vla-training-public/dist')
data=dist/'data/native';code=dist/'code/native'
def load(p):return json.loads(p.read_text())
def dump(p,val):p.write_text(json.dumps(val,ensure_ascii=False,indent=2,allow_nan=False))
def add(i,label,source):
 r=load(data/(i+'.json'))
 r['full_case_ko']=source
 dump(data/(i+'.json'),r)
 a=next(a for a in matrix if a['id']==i)
 a['note']=label
matrix=load(data/'matrix.json')
r=load(data/'humanvla.json')
f=r['full']; assert f['native']['status']=='completed'
def num(a):return f'{a:.8g}'
add('humanvla','저자 학생 정책의 영상·언어 경로 전체가 CPU·원본 NPU에서 실행. 원본 NPU 카메라 행동 최대차 0.001828. 온라인 HITR 가구 작업은 미검증.',
 dict(name='HumanVLA · 저자 학생 정책 전체',scope='공개 시연의 카메라 프레임·지시문. 누락된 관절 상태는 학습 평균. 별도 OMOMO 실측 관절 프레임에서 최종층 1회 갱신.',
 cpu='정책이 행동 28개를 반환. 별도 OMOMO 감독 손실 '+num(f['cpu']['loss'])+'.',native='원본 EfficientNet 영상 인코더·언어·정책·최종층 역전파 완료. 카메라 행동 최대차 '+num(f['native']['error']['camera_action']['max'])+', OMOMO 손실 '+num(f['native']['loss'])+'. 기록된 CPU 폴백 0개.',port='CPU 백본·FP32 NPU 최종층. 카메라 행동 최대차 '+num(f['port']['error']['camera_action']['max'])+', OMOMO 손실 '+num(f['port']['loss'])+'. 실제 가구를 옮기는 온라인 평가는 미검증.'))
r=load(data/'dreamvla.json');f=r['full'];patch=''
if (src/'policies/results/dream-full-native-type-fix.json').exists():
 fix=load(src/'policies/results/dream-full-native-type-fix.json')
 if fix.get('status')=='error':
  patch=' 자료형을 명시한 시도는 '+str(fix.get('message',''))[:90]+' 단계에서 중단.'
 elif fix.get('status')=='completed':patch=' 자료형 명시 포트의 전체 손실 '+num(fix['loss'])+'.'
strict={k:load(src/'policies/results'/('dream-full-'+k+'-fp32.json')) for k in ['cpu','native','native-type-fix','port']}
add('dreamvla','전체 FP32 원본 NPU는 자료형 문자열에서 중단. 자료형만 수정하면 손실 3.3962×10³⁸, 최종층 기울기 노름 0. CPU 백본·NPU 최종층 혼합 포트는 같은 갱신 후 최종층 가중치 일치.',
 dict(name='DreamVLA · 전체 FP32 정책 호출',scope='실제 LIBERO Object 연속 7프레임과 두 카메라. 734,043,576개 부동소수점 파라미터 FP32. 학습 대상은 DiT 최종층.',
 cpu='원본 손실 '+num(strict['cpu']['loss'])+' · 전체 순전파와 최종층 역전파·SGD 완료.',
 native='원본 forward에서 torch.xla.FloatTensor 문자열을 거부. 이를 명시적 dtype으로 바꾸고 난수 텐서 4개를 CPU와 맞춰도 독립된 임시 폴더에서 재실행해도 손실이 3.3962×10³⁸, 최종층 기울기 노름이 0. 문제 커널은 특정하지 못함.',
 port='CPU 백본·×8 NPU DiT 최종층의 손실 '+num(strict['port']['loss'])+'. 최종층 기울기 최대차 5.96×10⁻⁸, 갱신 후 최종층 가중치 일치.'))
for fn in ['human_full.py','dream_full.py']:
 f=src/'policies'/fn
 if f.exists():shutil.copyfile(f,code/f.name)
q=load(data/'pi0.json');o=src/'openpi'
for fk in ('graph-host-rng-tt','graph-host-rng-cpu','graph-fp32-cpu','graph-fp32-tt','graph-fp32-repeat-tt','graph-sampler-cpu','graph-sampler-tt','fp32-pinned','proj-matched-cpu','sgd-diff'):
 if (o/(fk+'.json')).is_file():q[fk]=load(o/(fk+'.json'))
if (o/'graph-host-rng-tt.log').exists():
 q['host_rng_diagnostics']=[line[:4500] for line in (o/'graph-host-rng-tt.log').read_text(errors='replace').splitlines() if 'error:' in line.lower() or 'failed to convert' in line.lower()][:4]
if (o/'graph-fp32-tt.log').is_file():
 q['full_fp32_diagnostics']=[s[-2500:] for s in (o/'graph-fp32-tt.log').read_text(errors='replace').splitlines() if 'failed to legalize' in s][:2]
if (o/'graph-sampler-tt.log').is_file():
 q['sampler_diagnostics']=[s[-2800:] for s in (o/'graph-sampler-tt.log').read_text(errors='replace').splitlines() if 'failed to legalize' in s][:2]
if (o/'fp32-pinned.json').is_file() and q.get('graph-fp32-tt',{}).get('error') and q['fp32-pinned']['stage']=='complete':
 a=next(v for v in matrix if v['id']=='pi0')
 a['cpu']+=' · 전체 FP32 '+num(q['fp32-pinned']['loss'])
 a['note']='체크포인트 50개 배열은 모두 FP32. 저자 기본 설정은 백본 계산에 BF16을 사용. 별도 전체 FP32 그래프도 TT에서 stablehlo.while 변환 오류.'
if (o/'episodes.json').is_file():
 q['closed_loop']=load(o/'episodes.json')
 r=next(a for a in matrix if a['id']=='pi0')
 r['note']+=' 같은 가중치에 평가 경로만 바꾼 3회와 학습 기기를 바꾸고 CPU에서 평가한 대조 2회를 실행했습니다.'
dump(data/'pi0.json',q)
for name in ['dream','human']:
 f=src/'policies'/f'{name}_full.py'
 if f.exists():shutil.copyfile(f,code/f.name)
g=src/'groot-full';shutil.copyfile(g/'evidence.zip',code/'groot-origin.zip');shutil.copyfile(g/'probe.py',code/'groot_original.py')
gr=load(data/'groot.json');gr['full_nvidia_base']=load(g/'comparison.json');dump(data/'groot.json',gr)
add('groot','NVIDIA 베이스의 원본 로더는 CPU·×8 NPU 모두 Eagle 설정의 flash_attn import에서 중단. 표의 행동 디코더 실험은 별도 LIBERO 미세조정 가중치.',
 dict(name='GR00T N1.5 · NVIDIA 원본 베이스',scope='공식 N1.5 태그와 3개 safetensors를 준비. PickNPlace 관측, CPU·×8 각각 원본 로더 3조건.',cpu='기본 BF16 정책과 FP32·BF16 모델 로더 모두 Eagle 구성의 flash_attn import에서 중단.',native='실기기 ×8에서 같은 세 로더 모두 동일 import에서 중단. 가중치 로드·행동 출력·갱신 0회.',port='별도의 LIBERO GGUF에서 얻은 입력·가중치로 카테고리 출력층을 세 경로로 검증. NVIDIA 베이스 전체를 복구했는지는 미검증.'))
for i,display in [('divla','Diffusion-VLA'),('dexvla','DexVLA')]:
 r=load(data/(i+'.json'));tt=r['decoder_trials'];c=tt['cpu-portable']['training'];port=tt.get('port',{})
 if i=='divla':
  desc='원본 샘플링은 .cuda()에서 중단. 원본 NPU 학습은 4 GiB 버퍼 할당에 실패.'
 else:
  desc='원본 샘플링은 .cuda()에서 중단. 원본 NPU 학습 손실 3.3929×10³⁸, 최종층 기울기 노름 0.'
 extra=(' 혼합 포트의 같은 손실 '+num(port['training']['loss'])+' · 행동 청크의 CPU 최대차 '+num(port['sampling']['against_cpu_max'])+'.' if port.get('status')=='completed' else ' 고정 입력에서 최종층 NPU의 순전파·기울기·SGD를 별도로 검증.')
 add(i,next(a['note'] for a in matrix if a['id']==i),dict(name=display+' · 저자 행동 전문가 전체',scope='3카메라 시연의 Qwen 특징·상태·행동. 원본 VLM을 포함한 정책 진입점은 CUDA 고정으로 CPU에서도 중단.',
 cpu='전문가 원본 FP32 학습은 BF16·FP32 자료형 충돌. 샘플링은 .cuda()에서 중단.',native=desc,port='잡음 생성 장치와 타임스텝 dtype을 명시한 CPU 전문가 손실 '+num(c['loss'])+'.'+extra))
if (data/'octo-episodes.json').is_file():
 pairs=load(data/'octo-episodes.json');r=load(data/'octo.json');r['full_closed_loop']=pairs
 compile_result=load(src/'policies/results/octo-native-stochastic-compile.json')
 compile_result['diagnostics']=[line[-3600:] for line in (src/'policies/logs/octo-native-stochastic-compile').read_text().splitlines() if 'failed to legalize' in line][:2]
 r['full_author_sampler_compile']=compile_result
 shutil.copyfile(src/'policies/octo_compile_sampler.py',code/'octo_compile_sampler.py')
 dump(data/'octo-compiler.json',compile_result)
 dump(data/'octo.json',r)
 m=next(v for v in matrix if v['id']=='octo')
 m['note']+=' 같은 초기 상태 원본 CPU '+str(pairs['arms']['cpu']['steps'])+'스텝 '+('성공' if pairs['cpu_success'] else '시간 초과')+', CPU 백본·NPU 확산 헤드 '+str(pairs['arms']['port']['steps'])+'스텝 '+('성공.' if pairs['port_success'] else '시간 초과.')
dump(data/'matrix.json',matrix)
