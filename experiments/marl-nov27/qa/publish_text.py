"""Write the Korean interpretation using the verified counts from the port."""
from pathlib import Path
import json
import subprocess
site=Path('/workspace/workspace/outputs/vla-web')
study=Path('/data/s2/minseok/marl-nov27')
summary=json.loads((study/'qa/site-summary.json').read_text())
groups=summary['protocols']
paired=summary['paired']
mid16,mid300,online,hi,hi_b=list(groups)[:5]
base='https://blackhole-vla-research-atlas.dla6415.chatgpt.site'
def values(protocol):
    return ['/'.join(map(str,groups[protocol][k])) for k in ['cpu_cpu','cpu_tt','tt_cpu','tt_tt']]
labels=['중간 정책 · 저자 300환경','중간 정책 · 시드 410–413, 4환경씩','상위 정책 · 시드 2026, 4환경','상위 정책 · 독립 시드 4027, 4환경']
table='| 과제와 초기 상태 | CPU 학습 → CPU 평가 | CPU 학습 → NPU 평가 | NPU 학습 → CPU 평가 | NPU 학습 → NPU 평가 |\n|---|---:|---:|---:|---:|\n'
for label,key in zip(labels,[mid300,mid16,hi,hi_b]):
    table+='| '+' | '.join([label]+values(key))+' |\n'
mid_path=study/'mid/author_runs'
parity=json.loads((mid_path/'author-xla-trained-xla-seed0-parity.json').read_text())
control=paired[mid300]
same=control['NPU 가중치 · 평가 장치 변경']
same_cpu=control['CPU 가중치 · 평가 장치 변경']
atcpu=control['CPU 평가 · 학습 장치 변경']
attt=control['NPU 평가 · 학습 장치 변경']
online_ratio='/'.join(map(str,groups[online]['tt_tt']))
a,b,c,d=values(mid300)
def original(path):
    return subprocess.check_output(['git','show','7419680135e1445d69f47bf7fa380e0b8023dd9d:'+path],cwd=site).decode()
def table_matrix():
    return f'''{table}
분수는 각 조건에서 원본 환경의 첫 종료가 성공인 횟수다. 행 안에서는 같은 체크포인트에서 출발했고 학습 입력과 평가 초기 상태 해시를 일치시켰다. 중간 정책의 NPU 추론은 TT-XLA, 상위 정책 표의 NPU 추론은 TTNN이다. 두 정책의 NPU 학습에는 TT-XLA를 사용했다. 원본 Isaac Gym Preview 4의 PhysX, 고정 보행 제어와 접촉 계산은 CPU에서 실행했다.'''
pair_table='| 같은 300개 초기 상태의 두 경로 | 둘 다 성공 | 첫 경로만 성공 | 둘째 경로만 성공 | 둘 다 실패 |\n|---|---:|---:|---:|---:|\n'
for label,stats in [('CPU 학습 가중치 · CPU 평가 / NPU 평가',same_cpu),('NPU 학습 가중치 · CPU 평가 / NPU 평가',same),('CPU 평가 고정 · CPU 학습 / NPU 학습',atcpu),('NPU 평가 고정 · CPU 학습 / NPU 학습',attt)]:
    pair_table+='| '+' | '.join([label]+[str(stats[k]) for k in ('both','first_only','second_only','neither')])+' |\n'
assets=(study/'qa/asset-links.md').read_text()
extra=(study/'qa/additional-findings.md').read_text()
mid_extra=(study/'qa/mid-extra.md').read_text()
new=f'''## 11월 27일 · Blackhole에서 PPO와 Adam을 학습하면

이전 포트는 선형층의 순·역전파를 TTNN에 올리고 PPO의 나머지 연산과 Adam을 CPU에서 실행했다. 이번에는 중간 정책 10,247개와 상위 정책 12,485개 파라미터를 각각 학습했다. 두 정책 모두 Blackhole에 가중치, 기울기, Adam의 1·2차 모멘트와 스텝 카운터를 두고 10회 갱신했다. 최종 학습 경로의 Torch/XLA CPU fallback 카운터는 둘 다 0이었다. 입력 적재와 측정 기록은 호스트에서 했다.

{table_matrix()}

### 중간 정책에서 추론 장치와 학습 장치를 각각 바꾸면

저자 calculator를 시드 0, subscenes 0으로 실행했다. NPU로 학습한 같은 가중치를 평가하면 CPU {c}, NPU {d}였고, 300쌍 중 {same['first_only']+same['second_only']}개는 성공 판정이 달랐다. 같은 실제 관측 {parity['action_components']//3:,}개에서 두 추론기의 최종 속도 명령 평균 절대차는 {parity['command_mae']:.8g}, 최대 절대차는 {parity['command_max']:.7g}였다. 스케일·클리핑 전 actor 원시 출력 MAE는 {parity['raw_mae']:.7g}였다. NPU 학습·NPU 평가에서 실패한 132개는 시간 초과 95개, 충돌 36개, 로봇 roll 종료 1개였다. CPU 학습·CPU 평가의 실패 131개는 각각 101개, 29개, 1개였다.

{pair_table}
NPU 평가에서 CPU 평가를 뺀 성공률 차이는 CPU 학습 가중치에서 −3.33%p(환경쌍 재표집 95% 구간 −6.33~−0.67%p), NPU 학습 가중치에서 +1.67%p(−1.00~+4.67%p)였다. 정확 McNemar 검정의 양측 p값은 각각 {same_cpu['mcnemar_exact_two_sided_p']:.3f}, {same['mcnemar_exact_two_sided_p']:.3f}이었다. 이 구간은 시드 0의 300개 환경을 짝지어 재표집한 값이다. 독립 학습 시드 간 분산과 다중 비교 보정은 포함하지 않았다.

중간 정책은 공개 가중치에 Adam을 새로 초기화했다. PPO 10회 뒤 CPU와 NPU 가중치의 최대 절대차는 2.98×10⁻⁷이었다. 동일 배치 비교 외에 Blackhole 정책이 원본 PhysX에서 직접 행동을 정해 수집한 1,600개 전이로 학습하고 같은 16환경에서 NPU로 재평가한 결과는 **{online_ratio}**였다. 수집 단계에서 CPU가 표준정규 난수를 공급했고, 정책 행동·가치·GAE와 returns는 Blackhole에서 계산했다.

{mid_extra}

### 상위 정책에서 같은 가중치로 성공과 실패가 갈린 장면

시드 2026에서 NPU 학습 후 CPU 평가와 TTNN 평가는 각각 1/4 성공했다. CPU에서는 환경 1이 7,621스텝에 목표 0.999 m에 도달했다. TTNN에서는 환경 1이 8,002스텝, 2.970 m에서 시간 초과했고 환경 0이 성공했다. 두 평가의 시작 해시는 환경별로 일치했다. 독립 시드 4027에서는 CPU로 학습한 가중치가 CPU에서 0/4, TTNN에서 1/4였고 NPU로 학습한 가중치는 CPU에서 1/4, TTNN에서 0/4였다.

![같은 NPU 학습 가중치를 CPU와 두 NPU 추론기로 평가했을 때, 동일 시각의 상자 위치 차이](../data/mapush-box-separation.png)

같은 체크포인트·시드 2026·환경 1에서, CPU와 TTNN 궤적의 상자 중심 사이 거리(XY)는 896스텝에서 0.112 m, 3,104스텝에서 1.006 m, 7,616스텝에서 2.817 m였다. 두 경로가 모두 끝나기 전까지 32스텝 간격으로 저장한 실제 상태 239쌍을 비교했다. 이 거리는 두 궤적 사이의 차이다. 위 성공 판정에는 각 궤적의 상자와 목표 사이 거리를 사용했다.

상위 정책의 주표는 양 장치에서 같은 분해식으로 LayerNorm을 구현해 학습한 결과다. 저자 OpenRL의 CPU 학습과 비교한 CPU 포트 actor 가중치 L2 차이는 1.34×10⁻⁶이었다. 시드 2026에서 원본 CPU 학습 가중치는 CPU·TTNN 평가 모두 1/4였고, CPU 포트 가중치는 두 평가에서 모두 2/4였다. 같은 CPU에서도 작은 구현 차이가 폐루프 성공을 바꿀 수 있었다.

{extra}

### 어떤 연산이 실패했고 Adam이 원인이었나

중간 정책을 기본 PyTorch 연산으로 옮기면 첫 epoch에 actor 기울기 노름이 6.44×10¹³, critic 기울기 노름이 무한대였다. FP32 합산과 선형층·LayerNorm·Gaussian 역전파를 수정했다. Huber loss의 기본 역전파는 CPU 호출 20회를 기록해, 같은 식을 요소별 연산으로 구현한 뒤 다시 학습했다.

상위 정책은 기본 LayerNorm 경로에서 세 번째 epoch에 actor 가중치가 비유한 값이 됐다. 같은 관측 256개에서 두 번째 LayerNorm의 출력 MAE가 2.67719였다. 평균·중심화·분산·역제곱근·affine을 명시한 뒤 MAE가 0.00139064로, actor 출력 MAE가 1.45829에서 0.00164338로 줄었다. 수정 경로에서는 10회 모두 가중치와 모멘트가 유한했다.

별도 실칩에서 저자의 **동일한 clipping 후 기울기**를 actor·critic에 각각 10회 입력했다. 체크포인트의 모멘트와 step 9990을 복원했을 때 step 10000까지 표준 PyTorch Adam은 저자 가중치를 매번 정확히 재현했고, Blackhole의 가중치 최대 절대차는 두 망 모두 2.98×10⁻⁸이었다. NPU actor의 최종 가중치 L2 오차는 기울기를 고정하면 8.81×10⁻⁸, PPO 역전파부터 다시 계산하면 0.03285였다. 이 실험에서 관측한 전체 PPO 차이의 주된 설명으로 Adam 산술을 지목할 수 없다.

### 재현 범위와 실험 자료

저자의 학습된 체크포인트에서 추가 학습했다. 1억 스텝의 수렴, 여러 독립 학습 시드의 평균 성공률, Blackhole에서의 원본 PhysX 구동은 미측정이다. Isaac Gym 원본 카메라가 CUDA 그래픽 컨텍스트를 열다가 종료 코드 139로 끝났으므로 영상은 성공·실패를 판정한 실제 PhysX 궤적을 다시 렌더링했다. 카메라 각도와 재생 시간은 학습 처리량 측정에 사용하지 않았다.

{assets}

'''
(s:=site/'marl/mapush.md').write_text(new+original('marl/mapush.md').replace('## 두 단계에서 무엇을 포팅했나','## 11월 25일 · 선형층 NPU·Adam CPU 포트').replace('## 저자 Isaac Gym CPU PhysX에서의 교차 평가','## 11월 25일 · CPU Adam으로 학습한 원본 환경 비교'))
synth=original('marl/synthesis.md')
head=synth[:synth.index('\n\n')]
prior=synth[synth.index('## 11월 25일 추가된 두 로봇 과제'):]
prior=prior.replace('## 11월 25일 추가된 두 로봇 과제','## 11월 25일 기준 결과 · MAPush는 CPU Adam, decPLM은 장치 Adam')
lead=f'''
**MAPush의 중간·상위 정책은 Blackhole에서 학습하고 실제 시뮬레이션에서 평가할 수 있다.** 11월 27일에는 두 정책의 actor·critic·PPO 역전파·Adam을 장치에 올렸다. 중간 정책을 NPU로 학습해 NPU로 평가하면 저자 300환경에서 {d}, 같은 방식으로 CPU에서 학습·평가하면 {a}였다. 이 표본에서 관측한 수치이며 장기 학습의 성능 차이는 검증하지 않았다.

{table_matrix()}

**연구 장비 선택.** CPU 물리를 함께 쓰고 정책이나 학습 연산을 포팅·검증할 수 있는 연구팀이라면 MAPush의 체크포인트 추가 학습, 온라인 수집과 폐루프 연구에 Blackhole을 활용할 수 있다. 원본 PyTorch 연산만으로는 중간·상위 정책 모두 안정적으로 학습하지 못했다. 기본 LayerNorm과 Huber 역전파 문제를 수정한 뒤에야 fallback 없이 10회 갱신했다. 기존 NVIDIA 시뮬레이터, 원본 센서, 논문 규모 학습을 한 장비에서 바로 재현해야 하는 연구실에는 단독 주 장비로 권하기 어렵다. 원 논문 규모까지 재현한 모델은 조사한 21종 중 0종이다.

세부 페이지에 장치별 성공이 엇갈린 초기 상태, CPU의 저자 구현 대조, Adam만 고정 기울기로 실행한 대조, 실제 평가 영상을 함께 실었다. [MAPush 학습과 rollout]({base}/models/mapush#experiments) · [포팅·실험 코드]({base}/models/mapush#code) · [환경별 결과 CSV]({base}/data/marl-episodes.csv)
'''
(site/'marl/synthesis.md').write_text(head+'\n'+lead+'\n'+prior)
