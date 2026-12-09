# Tenstorrent 로보틱스 연구 실험

Tenstorrent Blackhole에서 로보틱스 정책 21종의 원본 PyTorch·JAX 실행과 NPU 포팅을 비교한 실험 저장소입니다. 모델별 비교표에 학습 범위, CPU와 NPU에서 측정한 결과, rollout 성공 여부를 기록했습니다.

| 연구 자료 | 링크 |
|---|---|
| 21종 비교표 | [CPU·NPU 결과 보기](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/viewer/policy_comparison/results) |
| 포팅 코드와 연구 평가 | [실험별 수치와 실행 코드](https://blackhole-vla-training.dla6415.chatgpt.site/native-port#matrix) |
| 공개 포트 사용 여부 | [changh95 포트와 기존 실행 비교](#changh95-공개-포트와-실제-사용한-코드) |
| 시뮬레이터 rollout | [README에서 영상 16개 재생](#rollout-영상) · [VLA·조작 정책 MP4 13개 다운로드](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/tree/main/rollouts) · [MAPush·decPLM 3개 다운로드](media) |
| 텐서와 학습 결과 | [공개 데이터셋과 복원 예제](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results) |
| 외부 가중치와 데이터 | [배포처와 접근 조건](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/blob/main/sources/download-sources.csv) · [파일별 다운로드와 SHA-256](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/blob/main/sources/file-hash-matches.csv) |

## changh95 공개 포트와 실제 사용한 코드

**21종 비교표에서 모델과 버전이 정확히 맞는 `changh95` 공개 배포판은 GR00T N1.5였습니다.** 이 배포판의 CPU 참조 코드를 실제로 실행했습니다. 비교표의 GR00T 학습 수치는 별도로 포팅한 LIBERO 행동 디코더에서 나왔습니다. π₀도 두 실험이 혼동되기 쉽습니다. README의 π₀ 영상 5개는 원본 openpi JAX 정책으로 생성했고, `changh95` 배포판에서 대조한 모델은 π₀.₅입니다. 2026-12-09에 계정의 공개 Hugging Face 모델 76개와 GitHub 저장소, 기존 실행 코드 및 결과를 대조했습니다. [Hugging Face 계정](https://huggingface.co/changh95) · [GitHub 저장소](https://github.com/changh95?tab=repositories) · [21종 비교표](reports/model-comparison.csv)

| 모델 | 기존 실험에서 실행한 코드 | 확인한 차이 |
|---|---|---|
| **GR00T N1.5** | `changh95/GR00T-N1.5-3B-p150`의 **CPU FP32 참조 구현**으로 NVIDIA 베이스 가중치를 실행. 별도로 NVIDIA 원본 로더와 LIBERO 미세조정 가중치의 `CategorySpecificLinear`를 시험 | 같은 데모와 노이즈에서 공개 포트의 CPU 출력과 배포판에 수록된 NVIDIA FP32 기준 출력의 최대 차이는 **0.00000119 rad**. 원본 로더의 `flash_attn` 오류는 NVIDIA 코드에서 발생했습니다. 우리 LIBERO 행동층의 FP32 기울기는 CPU 대비 최대 차이 **1.19×10⁻⁷**이었습니다. GR1 포트와는 가중치·입출력·학습 목표가 달라 두 구현 간 전체 학습 오차는 미측정입니다. [공개 포트](https://huggingface.co/changh95/GR00T-N1.5-3B-p150/tree/a6a958d29f2a00ac3d608a667bd8f1d31cb49e15) · [기존 CPU 실행 코드](workspace/workspace/RDT2/experiments/compare_groot_p150_cpu.py) · [NVIDIA 원본 대조](experiments/port-nov30/threeway/groot-full/README.md) · [LIBERO 층과 가중치 출처](reports/vla-layer-references.json) |
| **π₀ / π₀.₅** | π₀ 영상 5개는 `pi0_libero`와 openpi JAX를 사용했고 장치 대조는 최종 투영층에서 수행. 별도 π₀ TTNN 실험은 Tenstorrent의 `tt-metal` 구현에 Blackhole 패치를 적용. `changh95`의 π₀.₅ 실험은 Galaxy 배포판의 CPU 참조 코드와 배포자가 저장한 NPU 출력을 사용 | π₀.₅의 동일 관측·노이즈 24개에서 정규화한 행동 7축의 평균 상관계수는 공개 단일 칩 v1 **0.999862**, 8칩 TP8-MC **0.999963**. 최대 절대 차이는 각각 **0.04885**, **0.04193**입니다. π₀와 π₀.₅ 사이의 동일 가중치 비교값은 없습니다. [π₀ 영상 생성 코드](experiments/port-nov30/threeway/openpi/closed_loop.py) · [π₀ TTNN 패치](experiments/vla7/pi0_blackhole.patch) · [π₀.₅ 실행 코드](workspace/workspace/RDT2/experiments/compare_changh95_pi05_cpu.py) · [공개 Galaxy 포트](https://huggingface.co/changh95/pi05-base-bh-galaxy/tree/92e1864fc0f369124a29017c972f3bf053fc1d63) |
| **OpenVLA · SmolVLA** | 앞선 전체 또는 가속 정책 실험에서 **Tenstorrent 조직의 TTNN 구현**을 사용. 21종 표의 OpenVLA 수치는 행동 어휘층, SmolVLA 수치는 expert MLP 층에서 얻음 | 이 두 모델 이름으로 배포된 `changh95` 포트와의 직접 비교 기록은 없습니다. [OpenVLA 실행 코드](experiments/vla7/official_openvla_model.py) · [SmolVLA 실행 코드](experiments/vla7/smol_native_roll.py) · [조직의 OpenVLA](https://github.com/tenstorrent/tt-metal/tree/825e70b4fd7dc51a622eba42ee2e119e7aca5dcf/models/experimental/openvla) · [조직의 SmolVLA](https://github.com/tenstorrent/tt-metal/tree/825e70b4fd7dc51a622eba42ee2e119e7aca5dcf/models/experimental/smolvla) |

GR00T 공개 포트에는 실제 p150 추론 결과도 있습니다. **배포자 측정**은 같은 50프레임에서 NPU와 FP32 CPU의 행동 상관계수 중앙값 **0.99998**, 최솟값 **0.96702**입니다. **우리 측정**은 CPU로 5개 에피소드의 50개 관측을 다시 추론해 다음 16스텝 팔 행동과 대조한 MSE **0.040352 rad²**입니다. 이 로컬 실험의 공개 포트 NPU 실행은 **0회**였습니다. 같은 개발자는 N1.6·N1.7도 공개했습니다. N1.6에는 Unitree G1이 MuJoCo에서 사과를 옮기는 별도 rollout 영상이 있습니다. 21종 표의 버전은 N1.5입니다. [배포자 측정](https://huggingface.co/changh95/GR00T-N1.5-3B-p150/blob/a6a958d29f2a00ac3d608a667bd8f1d31cb49e15/README.md) · [우리 50프레임 실행](workspace/workspace/RDT2/experiments/compare_groot_p150_dataset_cpu.py) · [N1.6 G1 rollout 영상과 코드](https://github.com/changh95/GR00T-WholeBodyControl-TT/tree/c232f29326477ce433a7de3a77a0a673d0c45ca6) · [N1.6](https://huggingface.co/changh95/GR00T-N1.6-3B-p150) · [N1.7](https://huggingface.co/changh95/GR00T-N1.7-3B-p150)

나머지 **17종**은 확인한 공개 카탈로그에서 같은 모델의 전용 `changh95` 포트를 찾지 못했고, 기존 실행 기록에서도 해당 포트 호출을 확인하지 못했습니다. **OpenVLA-OFT, HumanVLA, VLA-Adapter, MergeVLA, Diffusion-VLA, DexVLA, EdgeVLA, DreamVLA, RL4VLA, VLA-RFT, RLinf-VLA, ACT, Octo, Diffusion Policy, FlowPolicy, MAPush, decPLM**이 해당합니다. 유사한 이름의 X-VLA는 별도의 모델이고, Diffusion Planner는 자율주행 경로 계획 모델입니다. `tt_rsl_rl`은 RSL-RL용 학습 백엔드이며, MAPush·decPLM의 표 수치는 각각의 PPO 포트에서 나왔습니다. [X-VLA](https://huggingface.co/changh95/xvla-base-p150) · [Diffusion Planner](https://huggingface.co/changh95/diffusion-planner-p150) · [tt_rsl_rl](https://github.com/changh95/tt_rsl_rl) · [MAPush 코드](experiments/fp32-nov29/mid/resident_ppo.py) · [decPLM 코드](experiments/fp32-nov29/decplm)

**21종 외에 공개 포트를 직접 실행한 사례**도 있습니다.

| 모델 | 어느 부분을 사용했나 | 실측 결과 |
|---|---|---|
| **RDT2-FM** | `changh95/rdt2-base-p150`의 최적화 worker와 TTNN 추론을 실제 NPU에서 실행. 자체 TTML 구현과 같은 양팔 UR5e 샘플·시드로 비교. 별도 학습 실험에서는 공개 포트의 비전·언어 앞단에 자체 학습용 FM expert를 연결 | 기준 행동 대비 위치 좌표 최대 오차는 공개 worker **0.502 mm**, 공개 TTNN **0.889 mm**, 자체 TTML **5.526 mm**. **공개 worker와 자체 TTML을 직접 뺀 최대 차이는 5.300 mm**입니다. 각 구현의 원래 정밀도 설정으로 한 입력에서 다음 24스텝을 예측한 값입니다. [공개 포트](https://huggingface.co/changh95/rdt2-base-p150/tree/93e0e03be45ac35e4f6967b6d4ef8dee08db2981) · [공개 포트로 rollout하는 코드](workspace/workspace/RDT2/experiments/rollout_changh95_multitask.py) · [학습에 재사용한 부분](workspace/workspace/RDT2/tenstorrent/changh95_training.py) |
| **VLA-JEPA** | 공개 p150 포트의 CPU 참조와 NPU megakernel을 사용. Galaxy 실행은 비전·언어·행동 커널의 코어 격자 폭을 최대 12로 제한하는 패치를 적용 | LIBERO 4개 suite에서 task 0·초기 상태 0은 CPU와 NPU 모두 **4/4 성공**. task 1·초기 상태 1에서 NPU는 **3/4 성공**했고, 같은 Goal 에피소드에서 **CPU는 167스텝 성공, NPU는 300스텝 실패**했습니다. [공개 포트](https://huggingface.co/changh95/vla-jepa-base-p150/tree/43fb87df5edfe1e1362238733760f28fea25a763) · [Galaxy 패치](workspace/vla-jepa-rollout/npu/megakernel/grid-placement.patch) · [실제 실행 진입점](workspace/vla-jepa-rollout/npu/megakernel/start-galaxy.sh) |

아래 명령은 저장한 로컬 행동과 고정 리비전의 공개 기준 파일로 GR00T 데모, π₀.₅, RDT2 오차를 다시 계산합니다. Python 3.12와 인터넷 연결이 필요하며 NPU 없이 실행할 수 있습니다. GR00T 참조 구현 **19개**, π₀.₅ 참조·공통 코드 **20개**는 기존 실행 기록의 SHA-256을 공개 원본과 대조했습니다. 별도 π₀ TTNN 실험의 업스트림과 π₀.₅ p150 패키지 사이에는 같은 경로의 Python 파일 39개가 있고, 그중 25개의 내용이 일치합니다. [수치·에피소드별 결과·소스 해시](reports/changh95-comparison.json) · [재검산 코드](scripts/check_changh95.py) · [π₀.₅ p150 소스](https://huggingface.co/changh95/pi05-base-p150/tree/e2326a459d60574b739a853da6bda15e5049777a)

```bash
./scripts/reproduce.sh changh95-check
```

## 직접 재현하기

Linux에서 Git, FFmpeg와 Python을 준비한 뒤 다음 명령을 실행하세요. `videos`는 README의 원본 영상 16개를 검증합니다. `pusht-cpu`는 배포 가중치와 시연 데이터를 받아 CPU에서 **Diffusion Policy의 최종층을 두 번 학습하고 PushT를 새로 rollout**합니다. 이 실행에는 Python 3.12가 필요합니다.

```bash
git clone https://github.com/dla020501/tenstorrent-robotics-workspace.git
cd tenstorrent-robotics-workspace
./scripts/reproduce.sh videos
./scripts/reproduce.sh pusht-cpu --strict --out reproduced/pusht-cpu
```

기준 결과는 **199스텝 성공, 최고 보상 1.0**입니다. 새 영상은 `reproduced/pusht-cpu/rollout.mp4`, 해시와 수치는 같은 디렉터리의 `result.json`에 저장됩니다.

| 재현할 내용 | 케이스 또는 안내 |
|---|---|
| 기록된 VLA 행동을 LIBERO에 다시 적용 | `./scripts/reproduce.sh pi0-cpu` · `./scripts/reproduce.sh octo-port` |
| ACT 배포 정책으로 ALOHA를 새로 rollout | `./scripts/reproduce.sh act-release --strict` |
| VLA 7종의 가중치 기울기를 CPU에서 다시 계산 | `./scripts/reproduce.sh gradients-cpu` |
| Blackhole x8 장치에서 새로 실행 | [장치 확인과 PushT 실행](docs/reproduce.md#blackhole에서-실행하기) · [VLA 7종 CPU·NPU 대조](docs/reproduce.md#vla-7종의-층-기울기-대조) |
| VLA·조작 정책의 기록된 행동으로 시뮬레이션 실행 | [케이스별 명령·준비물·예상 결과](docs/reproduce.md#기록된-행동으로-물리-시뮬레이션-다시-돌리기) |
| MAPush 300개 환경·decPLM 15개 에피소드 재채점 | `./scripts/reproduce.sh mapush-scores` · `./scripts/reproduce.sh decplm-scores` |

[처음부터 따라 하는 설치·재현 안내](docs/reproduce.md) · [실행 스크립트](scripts/reproduce.sh) · [이번 실행에서 측정한 수치](reports/reproduction-checks.json)

## Rollout 영상

**Diffusion Policy · PushT, 시드 42.** 왼쪽은 원본 CPU 정책, 오른쪽은 마지막 Conv1d를 FP32로 포팅한 NPU 정책입니다. 같은 가중치에서 두 경로 모두 199스텝에 성공했습니다. 물리 시뮬레이션은 CPU에서 실행했습니다.

https://github.com/user-attachments/assets/44eb2a6b-96ea-4a2b-98ad-ed6666d6a40e

<details>
<summary>π₀ · LIBERO Object · 5개</summary>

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
<summary>Octo · LIBERO Object · 2개</summary>

**CPU 정책, 280스텝 제한 도달**

https://github.com/user-attachments/assets/8245186b-bcb1-4223-9dc8-4e6c2c5927ca

**NPU ScoreActor 부분 포팅, 280스텝 제한 도달**

https://github.com/user-attachments/assets/a2f295d8-8413-45e0-92ce-48ea5b696a47

</details>

<details>
<summary>ACT · ALOHA Transfer Cube · 3개</summary>

**배포 가중치 · 원본 CPU와 NPU 포팅 모두 300스텝에서 실패**

https://github.com/user-attachments/assets/db447105-5286-4f29-8784-c5528f3ec9d8

**CPU 학습 가중치 · 원본 CPU와 NPU 포팅 모두 300스텝에서 실패**

https://github.com/user-attachments/assets/e84a455c-2899-48a6-a6d9-c6a46a121d02

**NPU 학습 가중치 · 원본 CPU와 NPU 포팅 모두 300스텝에서 실패**

https://github.com/user-attachments/assets/ca5e67c2-b90a-4727-8295-1aac99687343

</details>

<details>
<summary>FlowPolicy · Adroit Hammer · 2개</summary>

**시드 42 · 원본 CPU와 포팅 정책 모두 200스텝에서 실패**

https://github.com/user-attachments/assets/36dbd23a-ee67-446f-9946-2f3f8c24df10

**시드 43 · 원본 CPU와 포팅 정책 모두 200스텝에서 실패**

https://github.com/user-attachments/assets/4a70940a-ad2c-440e-9419-6305dfb70e9c

</details>

<details>
<summary>MAPush · 같은 CPU 학습 가중치로 CPU·NPU 평가</summary>

위는 CPU 평가, 아래는 Blackhole FP32 평가입니다. 시드 0의 환경 2에서 CPU는 1,002스텝에 시간 제한에 도달했고 NPU는 967스텝에 목표를 달성했습니다. 결과가 갈린 환경을 골라 촬영했습니다. 초기 상태를 맞춘 300개 전체 환경의 성공 횟수는 CPU **169/300**, NPU **159/300**입니다. [원래 영상 생성 코드](experiments/fp32-nov29/mid/paired_video.py)

https://github.com/user-attachments/assets/73536af9-f933-4542-8aa7-bf1c46d99eb0

</details>

<details>
<summary>decPLM · PhysX 시드 42100 · CPU와 NPU 학습·평가 영상 2개</summary>

아래 두 영상은 CPU PhysX가 기록한 상태를 렌더링했습니다. 같은 초기 관측에서 두 실행 모두 700스텝을 마쳤고, 실험에서 정한 들어 올려 옮기기 기준을 충족하지 못했습니다. 세 시드와 다섯 학습·평가 조합 전체에서는 **4/15**회가 이 기준을 충족했습니다. [성공 판정 코드](experiments/fp32-nov29/decplm/score_fp32.py)

**CPU 학습 · CPU 정책 평가**

https://github.com/user-attachments/assets/38827ecc-2d9f-4aa7-8f86-9ec542b78a15

**NPU 학습 · NPU 정책 평가**

https://github.com/user-attachments/assets/51630eed-96b6-46b4-a0f6-994eb2e16915

</details>

영상별 조건과 SHA-256은 [VLA·조작 정책 13편](reports/rollout-videos.csv) 및 [MAPush·decPLM 3편](reports/marl-videos.csv)에서 확인할 수 있습니다.

## 실험 코드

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

## 외부 자료 받기

가중치·원본 시연·테스트 자산은 배포처에서 받을 수 있습니다. [SHA-256을 대조한 가중치와 데이터](sources/file-hash-matches.csv)에는 파일별 다운로드 주소가 있습니다. [외부 자산 경로 색인](sources/upstream-assets.tsv.gz)은 스냅샷의 파일 경로를 배포처의 고정 리비전에 연결합니다.

| 예제 자산 | 확인한 원본 |
|---|---|
| de-Spk0_man.pt | [배포처에서 보기](https://github.com/microsoft/VibeVoice/blob/303b2833e01cff4578ec278bbfe536da54bd19fe/demo/voices/streaming_model/de-Spk0_man.pt) |
| episode_floating_xarm_dex3.hdf5 | [배포처에서 보기](https://github.com/isaac-sim/IsaacSim/blob/87c95274f50836068b44eeb030bf62aa2108bdf8/source/extensions/isaacsim.replicator.teleop/isaacsim/replicator/teleop/tests/data/_episode_recorder/episode_floating_xarm_dex3.hdf5) |
| frame_250.safetensors | [배포처에서 보기](https://github.com/huggingface/lerobot/blob/b9cb121cb7d4e3e26ec5c906d08dda68d151ba52/tests/artifacts/datasets/lerobot/aloha_sim_insertion_human/frame_250.safetensors) |

세 파일은 원본 바이트 또는 Git LFS의 SHA-256으로 대조했습니다. [검증한 해시](sources/backup-examples.tsv)
