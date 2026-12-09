# Tenstorrent Blackhole 로보틱스 모델 포팅

로보틱스 정책 **21종**을 Blackhole에서 실행하며 작성한 포팅 코드와 실험 기록을 공개합니다. 원본 PyTorch·JAX를 그대로 실행한 결과, 직접 수정한 구현, 같은 입력이나 같은 초기 상태에서 얻은 측정값을 모델별로 연결했습니다. RDT2-FM과 VLA-JEPA는 외부 공개 포트를 사용한 별도 사례로 수록했습니다.

[모델별 코드](#모델별-포팅-코드) · [수정과 문제 해결](#포팅-중-수정한-코드와-검증-결과) · [학습 전후 결과](#학습-후-rollout은-개선됐나) · [rollout 영상 16편](#rollout-영상) · [PCIe x8 지연시간](#pcie-x8-지연시간) · [재현 명령](#직접-재현하기) · [changh95 포트 출처](#changh95-공개-포트와-실제-사용한-코드)

[서버 없이 자료 복원하기](docs/server-handoff.md) · [웹 측정값과 rollout 영상 오프라인 다운로드](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/resolve/c53086ffa0de43619e9139156b48d3258a710ba0/handoff/rollout-evidence.zip)

## 모델별 포팅 코드

[8종의 동일 가중치 rollout](#rollout-결과)과 [13종의 VLA 행동층·오프라인 RL 구현](#vla-행동층과-오프라인-rl-포트)에서 모델을 찾을 수 있습니다.

### Rollout 결과

같은 가중치와 초기 상태에서 정책을 실행했습니다. 모델명을 누르면 해당 NPU 구현을, **기록**을 누르면 실험 수치를 볼 수 있습니다. **성공/시행** 뒤의 정수는 종료 스텝입니다. 물리 시뮬레이션은 CPU에서 실행했습니다.

| 포팅 코드 · NPU 실행 범위 | CPU 평가 | NPU 평가 |
|---|---:|---:|
| [**MAPush**](experiments/fp32-nov29/mid/resident_ppo.py) · 중간 정책 · [기록](reports/reproduction-checks.json) | **169/300** (56.3%) | **159/300** (53.0%) |
| [**VLA-Adapter**](experiments/port-nov30/threeway/heads/adapter_roll.py) · 최종 투영층 · [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/vla-adapter.json) | **1/1** (128) | 원본층 **1/1** (156)<br>포트 **0/1** (280) |
| [**decPLM**](experiments/fp32-nov29/decplm/implementation/decplm_mujoco/backend.py) · 상·하위 정책 · [기록](reports/reproduction-checks.json) | **1/3** | **0/3** |
| [**Diffusion Policy**](experiments/port-nov30/device-only-kernels/diffusion_bridge/worker.py) · PushT 최종 Conv1d · [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/diffusion-policy.json) | **1/1** (199) | **1/1** (199) |
| [**π₀**](experiments/port-nov30/threeway/openpi/rollout_device.py) · JAX 정책의 최종 투영층 · [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/pi0-episodes.json) | **1/1** (166) | 원본층 **1/1** (138)<br>포트 **1/1** (166) |
| [**Octo-Small**](experiments/port-nov30/threeway/policies/octo_score_worker.py) · 확산 헤드 · [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/octo-episodes.json) | **0/1** (280) | **0/1** (280) |
| [**ACT**](experiments/fp32-nov29/tasks/act_full_roll.py) · 전체 정책 · [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/act.json) | **0/1** (300) | **0/1** (300) |
| [**FlowPolicy**](experiments/port-nov30/device-only-kernels/flow_bridge/worker.py) · Hammer 최종 Conv1d · [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/flowpolicy.json) | **0/2** (각 200) | **0/2** (각 200) |

**원본층**은 원래 프레임워크 연산을 NPU에서 실행한 경우이고, **포트**는 직접 작성한 FP32 연산입니다. 1/1은 초기 상태 하나에서 얻은 결과입니다.

<details>
<summary>8종의 가중치·시드와 rollout 실행 코드</summary>

- **MAPush**는 CPU 학습 가중치로 같은 초기 상태 300개를 평가했습니다. **decPLM**은 CPU 학습 가중치와 PhysX 시드 3개를 사용했고, 상자를 들어 올린 상태로 수평 10 cm 이상 옮기는 자체 기준을 적용했습니다. [MAPush 평가](experiments/fp32-nov29/mid/author_updated.py) · [decPLM 평가](experiments/fp32-nov29/decplm/rollout.py) · [성공 판정](experiments/fp32-nov29/decplm/score_fp32.py)
- **VLA-Adapter**는 Object-Pro 최종층을 96회 갱신한 뒤 LIBERO Object 초기 상태 0에서 비교했습니다. **π₀**와 **Octo**도 LIBERO Object 초기 상태 0에서 각각 마친 스텝을 기록했습니다. [VLA-Adapter 평가](experiments/port-nov30/threeway/heads/adapter_roll.py) · [π₀ 평가](experiments/port-nov30/threeway/openpi/closed_loop.py) · [Octo 평가](experiments/port-nov30/threeway/policies/octo_closed_loop.py)
- **Diffusion Policy**는 PushT 시드 42에서 양쪽 최고 보상 1.0, **ACT**는 배포 가중치를 사용한 ALOHA Transfer Cube 시드 42에서 양쪽 최고 보상 2.0을 기록했습니다. **FlowPolicy**는 Adroit Hammer 시드 42·43에서 평가했습니다. [PushT 평가](scripts/pusht.py) · [ACT 원본 평가](experiments/port-nov30/device-only-kernels/act_original_roll.py) · [FlowPolicy 원본 평가](experiments/port-nov30/device-only-kernels/flow_original_roll.py) · [포트 평가](experiments/port-nov30/regression/flow_roll.py)

</details>

### VLA 행동층과 오프라인 RL 포트

아래 13종은 NPU에서 검증한 부분과 그 측정값을 함께 표기했습니다. **출력 오차**는 같은 입력에서 CPU 기준과 포팅층 출력의 최대 절대차입니다. 과제 성공 횟수는 [학습 전후 rollout 표](#학습-후-rollout은-개선됐나)에서 볼 수 있습니다.

<details>
<summary><strong>VLA 10종</strong> · OpenVLA, OpenVLA-OFT, MergeVLA, HumanVLA, GR00T, Diffusion-VLA, DexVLA, EdgeVLA, SmolVLA, DreamVLA</summary>

| 모델 | 포팅 코드와 범위 | 측정 결과 |
|---|---|---|
| OpenVLA | [7B 정책의 행동 토큰 256행 갱신](experiments/port-nov30/threeway/rl/open_update.py) | 전체 어휘 교차엔트로피 손실은 CPU·포트 모두 **6.351371**. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/openvla.json) |
| OpenVLA-OFT | [행동 헤드의 마지막 4096→7 선형층](experiments/port-nov30/threeway/heads/fixed.py) | 출력 오차 **5.66×10⁻⁷**. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/openvla-oft.json) |
| MergeVLA | [전문가 4개를 병합한 정책의 마지막 896→7 선형층](experiments/port-nov30/threeway/heads/fixed.py) | 출력 오차 **2.76×10⁻⁷**. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/mergevla.json) |
| HumanVLA | [카메라·언어 입력 정책의 actor 최종층](experiments/port-nov30/threeway/policies/human_full.py) | 원본 NPU도 카메라 입력으로 행동을 출력. CPU와 최대차 **0.001828**. 원래 가구 이동 과제는 미측정. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/humanvla.json) |
| GR00T N1.5 | [LIBERO 행동 디코더의 로봇 유형별 선형층](experiments/port-nov30/threeway/policies/compare.py) | 출력 오차 **1.55×10⁻⁶**. NVIDIA 베이스의 [로더 실행 기록](experiments/port-nov30/threeway/groot-full/README.md) · [층 측정값](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/groot.json) |
| Diffusion-VLA | [U-Net 조건 입력층과 샘플링 경로](experiments/port-nov30/threeway/policies/dex_author.py) | 수정한 CPU 구현과 혼합 포트의 샘플 최대차 **6.32×10⁻⁶**. 원래 실물 과제 미측정. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/divla.json) |
| DexVLA | [Stage 1 ScaleDP 최종층과 샘플링 경로](experiments/port-nov30/threeway/policies/dex_author.py) | 수정한 CPU 구현과 혼합 포트의 샘플 최대차 **1.49×10⁻⁶**. 누락된 최종층 가중치는 초기화. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/dexvla.json) |
| EdgeVLA | [공개 가중치를 확보하지 못해 초기화한 투영층](experiments/port-nov30/regression/edge_train.py) | 출력 오차 **2.03×10⁻⁶**. 저자 체크포인트의 정책 성공률은 미측정. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/edgevla.json) |
| SmolVLA | [행동 expert 선형층](experiments/port-nov30/threeway/policies/compare.py) · [전체 정책의 마스크 수정](experiments/port-nov30/threeway/policies/smol_full.py) | expert 층 출력 오차 **1.19×10⁻⁶**. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/smolvla.json) |
| DreamVLA | [CPU 백본과 NPU 확산 디코더 최종층](experiments/port-nov30/threeway/policies/dream_full.py) | 동일 입력으로 한 번 갱신한 뒤 최종층 가중치가 CPU와 일치. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/dreamvla.json) |

</details>

<details>
<summary><strong>오프라인 RL 3종</strong> · RL4VLA, VLA-RFT, RLinf-VLA</summary>

세 방법은 같은 OpenVLA 특징과 기록된 행동 토큰 42개로 첫 갱신을 비교했습니다. 온라인 학습기의 의존성과 장치 초기화는 별도로 검사했습니다. [저자 손실 실행](experiments/port-nov30/threeway/rl/native_rl.py) · [온라인 학습 진입점 검사](experiments/port-nov30/threeway/rl/author_probe.py)

| 모델 | 포팅 코드와 범위 | 갱신 직전 손실 · CPU / 포트 |
|---|---|---|
| RL4VLA | [오프라인 PPO actor·critic](experiments/port-nov30/threeway/rl/rl_resident.py) | **0.2479229 / 0.2479210**. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/rl4vla.json) |
| VLA-RFT | [오프라인 GRPO 행동층](experiments/port-nov30/threeway/rl/rl_resident.py) | **0 / −2.38×10⁻⁷**. 월드 모델을 포함한 학습은 미검증. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/vla-rft.json) |
| RLinf-VLA | [오프라인 GRPO 행동층](experiments/port-nov30/threeway/rl/rl_resident.py) | **0 / −2.38×10⁻⁷**. 원본 Ray 워커는 장치 탐지에서 중단. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/rlinf-vla.json) |

</details>

[21종 CPU·원본 NPU·포트 비교표](reports/model-comparison.csv) · [모델별 원시 측정값](reports/model-metrics.csv) · [RDT2-FM·VLA-JEPA 코드와 출처](docs/changh95-ports.md)

## 포팅 중 수정한 코드와 검증 결과

### ACT에서 첫 배치의 KL 손실이 무한대가 된 경우

같은 가중치·배치·잠재 잡음에서 첫 총손실은 CPU **0.048999**, 원본 NPU **∞**였습니다. LayerNorm 20개의 평균과 분산을 FP32 쌍별 합산으로 계산하도록 순전파와 역전파를 교체하자 NPU 첫 총손실이 **0.047992**로 돌아왔습니다. 전체 모델의 행렬 연산에는 TF32가 허용됐습니다. 별도 ALOHA 큐브 전달 rollout에서는 양쪽 모두 **0/1**이었습니다. [LayerNorm 구현](experiments/port-nov30/device-only-kernels/act_norm.py) · [같은 배치의 세 경로 대조](experiments/port-nov30/device-only-kernels/full.py) · [측정값](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/act.json)

### Diffusion Policy와 FlowPolicy의 최종 Conv1d 역전파

두 정책 모두 NPU에서 최종 Conv1d의 가중치 기울기를 계산하다 중단됐습니다. 단일 스레드로 다시 실행한 로그에는 인덱스 버퍼 요청 **132 B**, 허용 **64 B**가 기록됐습니다. 시간축의 1×1 합성곱을 선형 투영으로 바꾸고 FP32 곱셈과 쌍별 합산으로 기울기를 계산했습니다. 갱신 가중치의 CPU 대비 최대차는 PushT **3.73×10⁻⁹**, Hammer **0**이었습니다. 같은 가중치의 rollout은 PushT 양쪽 **1/1**, Hammer 양쪽 **0/2**였습니다. [원본·포트 대조 코드](experiments/port-nov30/device-only-kernels/policy_compare.py) · [PushT 측정값](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/diffusion-policy.json) · [Hammer 측정값](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/flowpolicy.json)

### MAPush의 FP32 학습 그래프에 생긴 FP64 비교

중간 정책에서 Huber 손실과 clamp에 넘긴 Python 스칼라가 컴파일 과정에서 FP64 비교 6개를 만들었습니다. 입력과 같은 자료형의 텐서 상수로 교체한 뒤, 같은 PhysX 샘플 1,600개로 PPO와 Adam을 10회 다시 실행했습니다. 각 장치에서 수정 전과 후를 비교했을 때 최종 가중치 텐서 **21/21**이 비트 단위로 일치했습니다. [수정 전 코드](experiments/fp32-nov29/mid/diagnostic/pilot_resident_ppo.py) · [수정 후 코드와 그래프 검사](experiments/fp32-nov29/mid/resident_ppo.py) · [실행 기록](experiments/fp32-nov29/mid/README.md)

### SmolVLA의 불리언 마스크 오류

원본 NPU 경로는 위치 인덱스를 만들며 불리언 텐서에서 1을 빼는 곳에서 중단됐습니다. 마스크를 `int64`로 변환한 뒤 `cumsum`을 수행하자 같은 두 카메라 입력에서 전체 정책의 순전파와 최종층 SGD 1회를 마쳤습니다. 손실은 CPU **1.932294**, 수정 NPU **1.914286**이었습니다. [마스크 수정 코드](experiments/port-nov30/threeway/policies/smol_full.py) · [입력 해시·예외·수정 후 측정값](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/smolvla.json)

### VLA-Adapter의 합산 순서와 rollout 실패

같은 가중치와 초기 상태에서 원본 CPU는 **128스텝**, 원본층 NPU는 **156스텝**에 성공했지만 FP32 NPU 포트는 **280스텝**에 시간 초과했습니다. 합산 순서의 영향을 확인하려고 NPU 포트와 같은 순서로 곱하고 더하는 CPU 대조군을 추가했습니다. 이 대조군도 NPU 포트와 **동일한 행동열**로 280스텝에 실패했습니다. [네 경로의 구현](experiments/port-nov30/threeway/heads/adapter_roll.py) · [행동 해시](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/vla-adapter.json) · [비교 영상](https://blackhole-vla-training.dla6415.chatgpt.site/clips/native/adapter-threeway.mp4)

### π₀의 전체 JAX 그래프 컴파일과 최종층 부분 포트

원본 전체 FP32 그래프는 `stablehlo.while` 변환에서 중단됐습니다. 최종 투영층을 따로 꺼내 50스텝 입력을 64로 패딩하고, 손실 계산에서 패딩을 제외한 뒤 NPU에서 기울기와 SGD를 계산했습니다. 갱신된 최종층 가중치의 CPU 대비 최대차는 **0**이었습니다. 전체 그래프 컴파일은 이 환경에서 미해결입니다. [최종층 구현](experiments/port-nov30/threeway/openpi/padded_readout.py) · [컴파일 로그](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/pi0-compiler.json) · [전체 FP32와 최종층 측정값](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/pi0.json)

### 업스트림에 적용한 패치

**VLA-JEPA**에서는 Galaxy의 비전·언어·행동 커널이 사용할 코어 격자 폭을 최대 12로 제한했습니다. 패치 후 LIBERO 네 suite의 task 0은 CPU·NPU 모두 **4/4** 성공했고, task 1의 Goal 에피소드는 CPU 167스텝 성공, NPU 300스텝 실패였습니다. [변경 전후 diff](workspace/vla-jepa-rollout/npu/megakernel/grid-placement.patch) · [실행 스크립트](workspace/vla-jepa-rollout/npu/megakernel/start-galaxy.sh) · [에피소드별 결과](reports/changh95-comparison.json)

[decPLM 보상 함수의 인자 전달 수정](patches/workspace/workspace/Decentralized-Pinch-Lift-Move/drail_extensions/drail_extensions/research_bikram/mdp/rewards.py.patch) · [RDT2 학습 코드 수정](patches/workspace/workspace/RDT2/train.py.patch) · [TT-Metal·TTML 패치](patches/workspace/state/rdt2/metal-runtime-36dc937) · [커널별 재현 실험](experiments/fp32-nov29/kernel-audit)

## 학습 후 rollout은 개선됐나

아래에서는 **평가 장치를 고정하고 학습 전후 가중치만 바꿨습니다.** 각 행의 전후 비교에는 같은 초기 상태들을 사용했습니다.

| 모델 · 학습한 부분 | 평가 장치 | 학습 전 → 후 성공/시행 | 관찰과 영상 |
|---|---|---|---|
| **VLA-Adapter** · 최종층 256회 | CPU | **4/5 → 5/5** | 초기 상태 4에서 새로 성공. CPU·NPU에서 학습한 최종 가중치가 일치. [학습 전 영상](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-5-before.mp4) · [후 영상](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-5-after.mp4) · [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/adapter-256.json) |
| **Octo-Small** · 보정층 2회 | NPU | **1/3 → 2/3** | 초기 상태 2가 시간 초과에서 224스텝 성공으로 바뀜. [학습 전 영상](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-1-before.mp4) · [후 영상](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-1-after.mp4) · [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/expert-summary.json) |
| **Octo-Small** · 보정층 128회 | CPU / NPU | CPU **2/3 → 0/3**<br>NPU **1/3 → 0/3** | 보류 시연 10개 중 9개의 행동 오차가 줄었지만 rollout 성공은 감소. 2회 실험과 훈련 시연·배치도 다름. [학습 전 영상](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-2-before.mp4) · [후 영상](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-2-after.mp4) · [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/expert-summary.json) |
| **GR00T N1.5** · LIBERO 미세조정 가중치에 보정층 추가, 2회 | CPU | **3/3 → 2/3** | 훈련 손실은 0.019144에서 0.012917로 감소. [학습 전 영상](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-4-before.mp4) · [후 영상](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-4-after.mp4) · [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/expert-summary.json) |
| **OpenVLA 7B** · 행동 토큰 출력층 96회 | CPU | **1/1 → 1/1** | 같은 과제에서 82 → 85스텝. [학습 전 영상](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-6-before.mp4) · [후 영상](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-6-after.mp4) · [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/openrl-summary.json) |

MAPush 중간 정책은 **학습 장치만** 바꿔 같은 CPU 평가기로도 비교했습니다. 초기 상태 300개에서 CPU 학습은 **169/300**, NPU 학습은 **163/300** 성공했습니다. CPU 학습만 성공한 상태는 16개, NPU 학습만 성공한 상태는 10개였습니다. [측정 기록](reports/model-comparison.csv)

<details>
<summary><strong>나머지 모델의 rollout과 원 논문 과제 미측정 사례 보기</strong></summary>

| 모델 | 같은 평가 조건에서 얻은 결과 | 실험 범위 |
|---|---|---|
| **OpenVLA-OFT** | CPU **1/1 → 1/1**, 160 → 169스텝 | 7B 정책의 마지막 회귀층 학습. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/vla-learning-controls.json) |
| **MergeVLA** | CPU **1/1 → 1/1**, 176 → 272스텝 | 전문가 4개를 병합한 정책의 마지막 층 학습. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/vla-learning-controls.json) |
| **SmolVLA** | CPU **0/1 → 0/1** | 행동 expert 갱신 후에도 같은 초기 상태에서 실패. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/expert-summary.json) |
| **DreamVLA** | CPU **1/1 → 1/1**, 151 → 140스텝 | 저자 평가 절차의 종료 기록 기준. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/expert-summary.json) |
| **RL4VLA · VLA-RFT · RLinf-VLA** | 세 방법 각각 공통 LIBERO 과제 **1/1 → 1/1**, 82스텝 | 기록된 시연으로 행동층을 갱신. 원 논문의 온라인 RL 학습과 월드 모델을 포함한 성공률은 미측정. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/openrl-summary.json) |
| **Diffusion-VLA · DexVLA** | 두 모델 각각 대체 ALOHA 과제 CPU **0/1 → 0/1**, 300스텝 | Diffusion-VLA는 완성 정책 가중치 미확보, DexVLA는 Stage 1의 누락된 출력층을 초기화. 원래 실물 과제 성공률은 미측정. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/other-vlas.json) |
| **EdgeVLA** | 대체 디코더 CPU **0/1 → 0/1**, 280스텝 | 저자 체크포인트를 확보하지 못해 초기화한 투영층을 사용. 원래 정책 성공률은 미측정. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/other-vlas.json) |
| **HumanVLA** | 원래 가구 이동 과제 **미측정** | 별도 CPU PhysX 자세 추적에서 시작 프레임 5개의 평균 관절 오차는 **0.301507 → 0.299642 rad**. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/other-vlas.json) |

</details>

[21종 원본 CPU·원본 NPU·FP32 포트 비교표](reports/model-comparison.csv) · [모델별 학습·평가 코드와 영상](https://blackhole-vla-training.dla6415.chatgpt.site/) · [오차·커널 실측값](reports/model-metrics.csv)

## PCIe x8 지연시간

호스트에 입력을 준비하고 결과를 다시 받을 때까지의 **중앙값(p50)**입니다. MAPush는 상위 정책의 행동 한 번, attention은 BF16 순전파 한 번을 측정했습니다.

| 측정한 연산 | CPU | Blackhole Gen5 x8 |
|---|---:|---:|
| MAPush 상위 정책 · 배치 1 · rollout에 사용한 FP32 곱셈·쌍별 합산 | **0.3684 ms** | 20.4636 ms |
| Causal attention · 64토큰 · CPU 4스레드 | **0.0933 ms** | 0.2071 ms |
| Causal attention · 2,048토큰 · CPU 4스레드 | 16.3033 ms | **1.7081 ms** |

[MAPush 원시 측정값](reports/mapush-pcie-x8-latency.csv) · [attention 입력 크기별 p50·p95와 실제 PCIe 링크](experiments/fp32-nov29/latency-x8/attention/README.md)

## Rollout 영상

**Diffusion Policy · PushT**　왼쪽은 CPU, 오른쪽은 마지막 Conv1d를 NPU로 옮긴 정책입니다. 같은 시드 42에서 양쪽 모두 199스텝에 성공했습니다.

https://github.com/user-attachments/assets/44eb2a6b-96ea-4a2b-98ad-ed6666d6a40e

<details>
<summary>π₀ · 같은 초기 상태에서 다섯 경로 모두 성공 · 5편</summary>

**CPU 학습·CPU 평가, 166스텝 성공**

https://github.com/user-attachments/assets/8da4413a-2450-4e83-9483-61ca3006a290

**원본 프레임워크 NPU 최종층 평가, 138스텝 성공**

https://github.com/user-attachments/assets/92506ec0-b7a0-48fb-a5b4-5c1e63930db2

**별도 포팅한 NPU 최종층 평가, 166스텝 성공**

https://github.com/user-attachments/assets/2de60787-cc39-4b07-8ffd-130068f0f83e

**원본 프레임워크 NPU에서 최종층 갱신 후 CPU 평가, 156스텝 성공**

https://github.com/user-attachments/assets/e60ae75e-9fc5-4c92-ab17-65ea10c81fe3

**별도 포팅한 NPU 최종층 갱신 후 CPU 평가, 166스텝 성공**

https://github.com/user-attachments/assets/28b62fc8-a7f9-4555-b37f-66f7690a57b5

</details>

<details>
<summary>Octo · CPU와 NPU 모두 280스텝 시간 초과 · 2편</summary>

**CPU 정책, 280스텝 제한 도달**

https://github.com/user-attachments/assets/8245186b-bcb1-4223-9dc8-4e6c2c5927ca

**NPU ScoreActor 부분 포팅, 280스텝 제한 도달**

https://github.com/user-attachments/assets/a2f295d8-8413-45e0-92ce-48ea5b696a47

</details>

<details>
<summary>ACT · 시드 42에서 세 가중치 모두 큐브 전달 실패 · 3편</summary>

**배포 가중치 · 원본 CPU와 NPU 포팅 모두 300스텝에서 실패**

https://github.com/user-attachments/assets/db447105-5286-4f29-8784-c5528f3ec9d8

**CPU 학습 가중치 · 원본 CPU와 NPU 포팅 모두 300스텝에서 실패**

https://github.com/user-attachments/assets/e84a455c-2899-48a6-a6d9-c6a46a121d02

**NPU 학습 가중치 · 원본 CPU와 NPU 포팅 모두 300스텝에서 실패**

https://github.com/user-attachments/assets/ca5e67c2-b90a-4727-8295-1aac99687343

</details>

<details>
<summary>FlowPolicy · 시드 42·43에서 CPU와 NPU 모두 실패 · 2편</summary>

**시드 42 · 원본 CPU와 포팅 정책 모두 200스텝에서 실패**

https://github.com/user-attachments/assets/36dbd23a-ee67-446f-9946-2f3f8c24df10

**시드 43 · 원본 CPU와 포팅 정책 모두 200스텝에서 실패**

https://github.com/user-attachments/assets/4a70940a-ad2c-440e-9419-6305dfb70e9c

</details>

<details>
<summary>MAPush · 환경 2에서 CPU 시간 초과, NPU 성공 · 1편</summary>

위는 CPU 평가, 아래는 Blackhole FP32 평가입니다. 시드 0의 환경 2에서 CPU는 1,002스텝에 시간 제한에 도달했고 NPU는 967스텝에 목표를 달성했습니다. 결과가 갈린 환경을 골라 촬영했습니다. 초기 상태를 맞춘 300개 전체 환경의 성공 횟수는 CPU **169/300**, NPU **159/300**입니다. [원래 영상 생성 코드](experiments/fp32-nov29/mid/paired_video.py)

https://github.com/user-attachments/assets/73536af9-f933-4542-8aa7-bf1c46d99eb0

</details>

<details>
<summary>decPLM · 시드 42100에서 두 정책 모두 들기·이동 실패 · 2편</summary>

아래 두 영상은 CPU PhysX가 기록한 상태를 렌더링했습니다. 같은 초기 관측에서 두 실행 모두 700스텝을 마쳤고, 실험에서 정한 들어 올려 옮기기 기준을 충족하지 못했습니다. 세 시드와 다섯 학습·평가 조합 전체에서는 **4/15**회가 이 기준을 충족했습니다. [성공 판정 코드](experiments/fp32-nov29/decplm/score_fp32.py)

**CPU 학습 · CPU 정책 평가**

https://github.com/user-attachments/assets/38827ecc-2d9f-4aa7-8f86-9ec542b78a15

**NPU 학습 · NPU 정책 평가**

https://github.com/user-attachments/assets/51630eed-96b6-46b4-a0f6-994eb2e16915

</details>

영상별 조건과 SHA-256은 [VLA·조작 정책 13편](reports/rollout-videos.csv) 및 [MAPush·decPLM 3편](reports/marl-videos.csv)에서 확인할 수 있습니다.

[조작 정책 영상 13편 다운로드](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/tree/main/rollouts) · [MAPush·decPLM 영상 3편 다운로드](media)

## 직접 재현하기

Linux에서 Git, FFmpeg, Python 3.12를 준비하세요. 아래 명령은 공개 가중치와 시연 데이터를 받아 PushT 정책의 최종층을 CPU에서 두 번 학습하고 새 rollout을 생성합니다.

```bash
git clone https://github.com/dla020501/tenstorrent-robotics-workspace.git
cd tenstorrent-robotics-workspace
./scripts/reproduce.sh pusht-cpu --strict --out reproduced/pusht-cpu
```

기준은 **199스텝 성공, 최고 보상 1.0**입니다. 새 영상은 `reproduced/pusht-cpu/rollout.mp4`, 수치와 행동 해시는 같은 디렉터리의 `result.json`에 저장됩니다.

| 확인할 내용 | 저장소 루트에서 실행 |
|---|---|
| README 영상 16편의 SHA-256·프레임 수·길이 | `./scripts/reproduce.sh videos` |
| ACT 배포 정책으로 새 CPU rollout | `./scripts/reproduce.sh act-release --strict` |
| π₀·Octo의 기록된 행동으로 물리 시뮬레이션 재실행 | `./scripts/reproduce.sh pi0-cpu` 또는 `./scripts/reproduce.sh octo-port` |
| MAPush·decPLM의 기록된 종료 상태와 성공 횟수 재채점 | `./scripts/reproduce.sh mapush-scores` 또는 `./scripts/reproduce.sh decplm-scores` |
| VLA 7종의 층 기울기 / changh95 포트의 출력 오차 재계산 | `./scripts/reproduce.sh gradients-cpu` 또는 `./scripts/reproduce.sh changh95-check` |

[Blackhole x8 장치 확인과 실행 명령](docs/reproduce.md#blackhole에서-실행하기) · [전체 설치·재현 안내](docs/reproduce.md) · [실행 스크립트](scripts/reproduce.sh)

## changh95 공개 포트와 실제 사용한 코드

| 모델 | 어떤 코드를 썼나 | 공개 포트와 대조한 결과 |
|---|---|---|
| **GR00T N1.5** | 공개 포트의 CPU 참조 구현을 실행. 위 학습 표는 별도 LIBERO 보정층 실험 | 공개 CPU 구현과 NVIDIA FP32 데모 기준의 최대 차이 **0.00000119 rad**. 이 비교에서 로컬 NPU 전체 정책 실행은 0회. |
| **π₀ / π₀.₅** | 위 π₀ 영상은 원본 openpi JAX. 공개 π₀.₅는 별도 CPU 참조 실행 | 동일 관측 24개의 CPU 출력과 배포자의 단일 칩 NPU 출력 간 평균 상관계수 **0.999862**. |
| **OpenVLA · SmolVLA** | 앞선 가속 정책 실험에서 Tenstorrent 조직의 TTNN 구현을 사용 | 확인한 공개 목록에 같은 이름의 changh95 전용 배포판이 없었고 직접 비교는 미측정. |
| **RDT2-FM** · 21종 외 | 공개 worker와 자체 TTML 정책을 실제 NPU에서 평가 | TwoArmLift에서 공개 worker로 평가한 배포 가중치와 1,959스텝 학습 가중치 모두 **0/3**. 별도 UR5e 샘플에서 공개 worker와 자체 TTML의 예측 위치 최대 차이 **5.300 mm**. [기록](reports/rdt2-measurements.csv.gz) |
| **VLA-JEPA** · 21종 외 | 공개 NPU 포트에 Galaxy 코어 배치 패치를 적용 | LIBERO 4개 suite의 task 0에서 CPU·NPU 모두 **4/4**. task 1의 같은 Goal 에피소드에서는 **CPU 167스텝 성공, NPU 300스텝 실패**. |

[21종별 포트 출처·가중치·실행 코드](docs/changh95-ports.md) · [비교값과 소스 해시](reports/changh95-comparison.json) · [오차 재검산 스크립트](scripts/check_changh95.py)

## 실험 코드

서버에서 사용한 [원본 학습·평가 스크립트](experiments)에는 당시 체크포인트 경로와 장치 번호가 들어 있습니다. 새 머신에서 시작할 때는 [재현 스크립트](scripts/reproduce.sh)와 [설치·실행 안내](docs/reproduce.md)를 사용하세요.

| 찾는 자료 | 위치 |
|---|---|
| 원본 PyTorch·JAX 진입점, CPU·원본 NPU·직접 포트 대조 | [저자 코드 호출](experiments/port-nov30/threeway/origin-checks) · [실험 코드](experiments/port-nov30/threeway) · [웹 결과표](https://blackhole-vla-training.dla6415.chatgpt.site/native-port#matrix) |
| MAPush Adam·decPLM 시뮬레이션·RDT2 | [Adam 대조 코드](experiments/marl-nov27/adam_control/fixed_adam.py) · [에포크별 측정값](reports/mapush-adam-epochs.csv) · [decPLM MuJoCo](workspace/workspace/Decentralized-Pinch-Lift-Move/decplm_mujoco) · [RDT2 구현](workspace/workspace/RDT2/tenstorrent) · [시뮬레이터 커널](workspace/workspace/tt_isaac/kernels) |
| 직접 생성한 실험 텐서와 결과표 | [Hugging Face 결과 데이터셋](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results) · [21종 결과표](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/viewer/policy_comparison/results) · [텐서 한 개 복원 예제](tools/public_results/read_result.py) |

## 외부 자료 받기

실험에 사용한 원본 가중치, 시연 데이터, 시뮬레이터 자산은 각 배포처에서 받을 수 있습니다. [업스트림 저장소와 커밋](sources/repositories.tsv) · [자료별 다운로드 주소](sources/download-sources.csv) · [SHA-256으로 확인한 파일](sources/file-hash-matches.csv) · [원래 경로와 리비전 색인](sources/upstream-assets.tsv.gz)
