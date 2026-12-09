# Tenstorrent 로보틱스 연구 실험

Tenstorrent Blackhole에서 로보틱스 정책 21종의 원본 PyTorch·JAX 실행과 NPU 포팅을 비교한 실험 저장소입니다. 모델별 비교표에 학습 범위, CPU와 NPU에서 측정한 결과, rollout 성공 여부를 기록했습니다.

| 연구 자료 | 링크 |
|---|---|
| 21종 비교표 | [CPU·NPU 결과 보기](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/viewer/policy_comparison/results) |
| 포팅 코드와 연구 평가 | [실험별 수치와 실행 코드](https://blackhole-vla-training.dla6415.chatgpt.site/native-port#matrix) |
| 시뮬레이터 rollout | [영상 13개](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/tree/main/rollouts) · [영상별 실험 조건](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/blob/main/reports/rollout-videos.csv) |
| 텐서와 학습 결과 | [공개 데이터셋과 복원 예제](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results) |
| 외부 가중치와 데이터 | [배포처와 접근 조건](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/blob/main/sources/download-sources.csv) · [파일별 다운로드와 SHA-256](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/blob/main/sources/file-hash-matches.csv) |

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
