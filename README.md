# Tenstorrent Blackhole 로보틱스 실험 결과

로보틱스 정책 21종에서 원본 PyTorch·JAX 코드와 Blackhole 포트를 비교했습니다. NPU가 맡은 범위는 모델마다 다릅니다. 표의 **성공/시행**은 실제 에피소드 수입니다. 1/1이면 해당 초기 상태에서 한 번 실행해 성공했다는 뜻입니다.

[학습 전후 성공률](#학습-후-rollout은-개선됐나) · [PCIe x8 지연시간](#pcie-x8-지연시간) · [영상 16편](#rollout-영상) · [재현 명령](#직접-재현하기) · [changh95 포트 비교](#changh95-공개-포트와-실제-사용한-코드)

## Rollout 결과

**PushT는 두 장치에서 모두 성공했고, VLA-Adapter는 NPU 최종층 구현에 따라 성공과 실패가 갈렸습니다.** 아래 각 행은 가중치와 초기 상태를 고정하고 정책을 평가할 장치나 구현만 바꾼 결과입니다. 물리 시뮬레이션은 CPU에서 실행했습니다.

| 정책 · 조건 | CPU 평가 | NPU 평가 |
|---|---:|---:|
| **MAPush** · 중간 정책 | **169/300** (56.3%) | **159/300** (53.0%) |
| **VLA-Adapter** · 96회 학습 | **1/1** (128) | 원본층 **1/1** (156)<br>포트 **0/1** (280) |
| **decPLM** · 들기·이동 | **1/3** | **0/3** |
| **Diffusion Policy** · PushT | **1/1** (199) | **1/1** (199) |
| **π₀** · LIBERO | **1/1** (166) | 원본층 **1/1** (138)<br>포트 **1/1** (166) |
| **Octo-Small** · LIBERO | **0/1** (280) | **0/1** (280) |
| **ACT** · 큐브 전달 | **0/1** (300) | **0/1** (300) |
| **FlowPolicy** · Hammer | **0/2** (각 200) | **0/2** (각 200) |

괄호 안의 정수는 종료 스텝입니다. VLA-Adapter는 NPU 포트와 같은 순서로 합산한 **CPU 대조군도 280스텝에 실패**했고, 적용한 행동열이 포트와 일치했습니다. [세 경로 영상](https://blackhole-vla-training.dla6415.chatgpt.site/clips/native/adapter-threeway.mp4) · [네 경로의 측정값](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/vla-adapter.json)

<details>
<summary>표에 사용한 가중치·시드·NPU 포팅 범위</summary>

- **MAPush·decPLM**은 CPU에서 학습한 같은 가중치로 평가했습니다. MAPush는 같은 초기 상태 300개, decPLM은 PhysX 시드 3개입니다. decPLM은 상자를 들어 올린 뒤 수평으로 10 cm 이상 옮기는 자체 기준을 사용했습니다.
- **VLA-Adapter·π₀**는 각각 Object-Pro 행동 헤드와 openpi JAX 정책의 최종 투영층만 바꿨습니다. ‘원본층’은 원래 프레임워크 연산을 NPU로 보낸 경로, ‘포트’는 직접 작성한 FP32 연산입니다. **Octo**는 LIBERO Object 초기 상태 0에서 확산 헤드를 NPU로 옮겼습니다.
- **PushT**는 시드 42에서 최종 Conv1d를 포팅했고 양쪽 최고 보상은 1.0입니다. **ACT**는 시드 42의 ALOHA Transfer Cube에서 배포 가중치를 사용했고 양쪽 최고 보상은 2.0입니다. **FlowPolicy**는 Adroit Hammer 시드 42·43에서 평가했습니다.

[에피소드별 측정값](reports/reproduction-checks.json) · [영상별 실험 조건](reports/rollout-videos.csv)

</details>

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

[Hugging Face 21종 결과표](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/viewer/policy_comparison/results) · [실험 텐서와 복원 예제](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results) · [포팅 연구 평가](https://blackhole-vla-training.dla6415.chatgpt.site/native-port#matrix)

<details>
<summary>모델별 실행 코드와 포팅 자료</summary>

| 실험 | 코드와 측정값 |
|---|---|
| 원본 PyTorch·JAX와 NPU 포팅 대조 | [실험 코드](experiments/port-nov30/threeway) · [원 논문 코드의 실행 진입점](experiments/port-nov30/threeway/origin-checks) · [모델별 비교표](reports/model-comparison.csv) |
| π₀·Octo rollout | [π₀ 폐루프 실행](experiments/port-nov30/threeway/openpi/closed_loop.py) · [Octo 폐루프 실행](experiments/port-nov30/threeway/policies/octo_closed_loop.py) |
| OpenVLA-OFT·VLA-Adapter·MergeVLA 및 RL 학습 | [액션 헤드 대조](experiments/port-nov30/threeway/heads) · [정책 업데이트와 PPO](experiments/port-nov30/threeway/rl) |
| ACT·Diffusion Policy·FlowPolicy | [장치 연산과 rollout 코드](experiments/port-nov30/device-only-kernels) · [정책별 학습과 실행](experiments/vla7) |
| MAPush·decPLM | [MAPush Adam 대조 코드](experiments/marl-nov27/adam_control/fixed_adam.py) · [에포크별 측정값](reports/mapush-adam-epochs.csv) · [decPLM MuJoCo 포팅](workspace/workspace/Decentralized-Pinch-Lift-Move/decplm_mujoco) |
| FP32 오차·커널·PCIe x8 지연시간 | [커널 실험](experiments/fp32-nov29/kernel-audit) · [지연시간 측정 코드](experiments/fp32-nov29/latency-x8) · [x8 측정 결과](reports/mapush-pcie-x8-latency.csv) |
| RDT2·시뮬레이션 | [RDT2 Tenstorrent 구현](workspace/workspace/RDT2/tenstorrent) · [시뮬레이션 커널](workspace/workspace/tt_isaac/kernels) · [RDT2 수치 보고서](reports/rdt2-measurements.csv.gz) |
| 수치 결과 복원 | [파일 하나를 내려받아 검증하는 코드](tools/public_results/read_result.py) · [결과 생성·검증에 사용한 코드](tools/public_results) |

실험 스크립트에는 당시 연구 서버의 경로와 장치 설정이 들어 있습니다. 외부 모델과 시뮬레이터를 준비할 때는 [체크아웃 리비전](sources/repositories.tsv)과 [자료별 배포처](sources/download-sources.csv)를 사용하세요. 업스트림 코드에 적용한 수정은 [패치 목록](patches)에 있습니다.

</details>

## 외부 자료 받기

가중치·원본 시연·테스트 자산은 배포처에서 받을 수 있습니다. [SHA-256을 대조한 가중치와 데이터](sources/file-hash-matches.csv)에는 파일별 다운로드 주소가 있습니다. [외부 자산 경로 색인](sources/upstream-assets.tsv.gz)은 스냅샷의 파일 경로를 배포처의 고정 리비전에 연결합니다.

<details>
<summary>배포처와 SHA-256을 확인한 예제 자산</summary>

| 예제 자산 | 확인한 원본 |
|---|---|
| de-Spk0_man.pt | [배포처에서 보기](https://github.com/microsoft/VibeVoice/blob/303b2833e01cff4578ec278bbfe536da54bd19fe/demo/voices/streaming_model/de-Spk0_man.pt) |
| episode_floating_xarm_dex3.hdf5 | [배포처에서 보기](https://github.com/isaac-sim/IsaacSim/blob/87c95274f50836068b44eeb030bf62aa2108bdf8/source/extensions/isaacsim.replicator.teleop/isaacsim/replicator/teleop/tests/data/_episode_recorder/episode_floating_xarm_dex3.hdf5) |
| frame_250.safetensors | [배포처에서 보기](https://github.com/huggingface/lerobot/blob/b9cb121cb7d4e3e26ec5c906d08dda68d151ba52/tests/artifacts/datasets/lerobot/aloha_sim_insertion_human/frame_250.safetensors) |

세 파일은 원본 바이트 또는 Git LFS의 SHA-256으로 대조했습니다. [검증한 해시](sources/backup-examples.tsv)

</details>
