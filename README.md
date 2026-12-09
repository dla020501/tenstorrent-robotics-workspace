# Tenstorrent 로보틱스 연구 실험

Tenstorrent Blackhole에서 로보틱스 정책 21종의 원본 PyTorch·JAX 실행과 NPU 포팅을 비교한 실험 저장소입니다. 모델별 비교표에 학습 범위, CPU와 NPU에서 측정한 결과, rollout 성공 여부를 기록했습니다.

| 연구 자료 | 링크 |
|---|---|
| 21종 비교표 | [CPU·NPU 결과 보기](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/viewer/policy_comparison/results) |
| 포팅 코드와 연구 평가 | [실험별 수치와 실행 코드](https://blackhole-vla-training.dla6415.chatgpt.site/native-port#matrix) |
| 시뮬레이터 rollout | [영상 13개](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/tree/main/rollouts) · [영상별 실험 조건](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/blob/main/reports/rollout-videos.csv) |
| 텐서와 학습 결과 | [공개 데이터셋과 복원 예제](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results) |
| 외부 가중치와 데이터 | [배포처와 접근 조건](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/blob/main/sources/download-sources.csv) · [파일별 다운로드와 SHA-256](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/blob/main/sources/file-hash-matches.csv) |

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

각 영상은 특정 초기 상태에서 녹화한 한 회차입니다. [프레임 수·실험 조건·파일 해시](reports/rollout-videos.csv)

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
