# `changh95` 공개 포트에서 가져와 사용한 코드와 대조 결과

이 문서는 [`changh95` 공개 모델·코드](https://huggingface.co/changh95)([GitHub](https://github.com/changh95?tab=repositories))에서 **실제로 가져와 실행하거나 대조한 4종(GR00T N1.5, π₀.₅, RDT2-FM, VLA-JEPA)**의 범위와 실측 결과를 정리합니다.

| 모델 | `changh95`에서 가져온 코드·리비전 | 실측 및 대조 결과 |
|---|---|---|
| **GR00T N1.5** | [`changh95/GR00T-N1.5-3B-p150`](https://huggingface.co/changh95/GR00T-N1.5-3B-p150/tree/a6a958d29f2a00ac3d608a667bd8f1d31cb49e15)의 **CPU FP32 참조 구현**으로 NVIDIA 베이스 가중치 실행 *(21종 표의 LIBERO 보정층 학습은 별도 실험)* | • 동일 데모·노이즈에서 공개 포트 CPU 출력 vs 배포판 내 NVIDIA FP32 기준 출력 최대차 **0.00000119 rad**.<br>• 배포자 p150 50프레임 측정: NPU vs CPU 상관계수 중앙값 **0.99998**(최솟값 `0.96702`). 우리 50프레임 CPU 재추론 16스텝 팔 행동 MSE **0.040352 rad²**(로컬 NPU 전체 실행 0회).<br>• [CPU 실행 코드](../workspace/workspace/RDT2/experiments/compare_groot_p150_cpu.py) · [50프레임 실행](../workspace/workspace/RDT2/experiments/compare_groot_p150_dataset_cpu.py) · [배포자 측정](https://huggingface.co/changh95/GR00T-N1.5-3B-p150/blob/a6a958d29f2a00ac3d608a667bd8f1d31cb49e15/README.md) |
| **π₀.₅** | [`changh95/pi05-base-bh-galaxy`](https://huggingface.co/changh95/pi05-base-bh-galaxy/tree/92e1864fc0f369124a90017c972f3bf053fc1d63) · [`changh95/pi05-base-p150`](https://huggingface.co/changh95/pi05-base-p150/tree/e2326a459d60574b739a853da6bda15e5049777a)의 **CPU 참조 구현**과 배포자 저장 NPU 출력 대조 *(README의 π₀ 영상 5편은 원본 openpi JAX)* | • 동일 관측·노이즈 24개에서 정규화 행동 7축 평균 상관계수: 단일 칩 v1 **0.999862**(최대 절대차 `0.04885`), 8칩 TP8-MC **0.999963**(최대 절대차 `0.04193`).<br>• [π₀.₅ 실행 코드](../workspace/workspace/RDT2/experiments/compare_changh95_pi05_cpu.py) |
| **RDT2-FM** | [`changh95/rdt2-base-p150`](https://huggingface.co/changh95/rdt2-base-p150/tree/93e0e03be45ac35e4f6967b6d4ef8dee08db2981)의 **최적화 worker와 TTNN 추론**을 실제 NPU에서 실행하고, 학습 실험에서는 비전·언어 앞단에 자체 FM expert 연결 | • 동일 UR5e 샘플·시드 24스텝 기준 행동 대비 위치 최대 오차: 공개 worker **0.502 mm**, 공개 TTNN **0.889 mm**, 자체 TTML **5.526 mm**.<br>• **공개 worker와 자체 TTML 직접 비교 최대차 5.300 mm**. TwoArmLift 공개 worker rollout은 배포/1,959스텝 모두 **0/3**.<br>• [rollout 코드](../workspace/workspace/RDT2/experiments/rollout_changh95_multitask.py) · [학습 재사용](../workspace/workspace/RDT2/tenstorrent/changh95_training.py) · [RDT2 수치(HF)](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/blob/main/reports/rdt2-measurements.csv.gz) |
| **VLA-JEPA** | [`changh95/vla-jepa-base-p150`](https://huggingface.co/changh95/vla-jepa-base-p150/tree/43fb87df5edfe1e1362238733760f28fea25a763)의 **CPU 참조 구현과 NPU megakernel** 사용(Galaxy 실행 시 비전·언어·행동 코어 격자 폭 ≤12 제한 패치 적용) | • LIBERO 4개 suite task 0(초기 상태 0)에서 CPU·NPU 모두 **4/4 성공**.<br>• task 1(초기 상태 1)에서 NPU **3/4 성공**; 같은 Goal 에피소드에서 **CPU 167스텝 성공, NPU 300스텝 실패**.<br>• [Galaxy 패치](../workspace/vla-jepa-rollout/npu/megakernel/grid-placement.patch) · [실행 스크립트](../workspace/vla-jepa-rollout/npu/megakernel/start-galaxy.sh) · [CPU 영상](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/extra-jepa-cpu-libero_goal.mp4) · [NPU 영상](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/extra-jepa-tt-libero_goal.mp4) |

## 재검산 실행

아래 명령은 저장한 로컬 행동과 고정 리비전의 공개 기준 파일로 GR00T 데모, π₀.₅, RDT2 오차를 NPU 없이 다시 계산합니다(GR00T 참조 구현 19개, π₀.₅ 참조·공통 코드 20개의 SHA-256 대조 포함). [수치·에피소드별 결과·소스 해시](../reports/changh95-comparison.json) · [재검산 코드](../scripts/check_changh95.py)

```bash
./scripts/reproduce.sh changh95-check
```
