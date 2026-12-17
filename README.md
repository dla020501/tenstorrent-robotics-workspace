# Tenstorrent Blackhole 로보틱스 · VLA · RL 포팅 및 실험 기록

**Tenstorrent Blackhole(Galaxy 32칩 · PCIe Gen5 ×8)**에서 로보틱스 정책 **21종**과 **RDT2-FM/VQ · VLA-JEPA · SmolVLA(4칩 400회) · 물리 시뮬레이터(`tt_isaac`) · TD-MPC2 월드 모델**을 실제로 포팅·학습·평가한 코드, SDK 패치, 실측 수치, 시뮬레이션 영상, 그리고 **Tenstorrent의 부족한 점과 해결·미해결 내역**을 공개합니다.

> [!IMPORTANT]
> **핵심 요약:**
> - **대표 결과:** PushT **199스텝 성공(CPU·NPU 동일)** · π₀ LIBERO **5경로 모두 성공** · VLA-Adapter **4/5 → 5/5** · MAPush 300환경 **CPU 169/300 vs NPU 159/300** · VLA-JEPA task 0 **4/4**(task 1 Goal CPU 성공/NPU 실패) · SmolVLA 4칩 400회 **0/400 (0%)**.
> - **잘 동작한 영역:** 큰 텐서의 BF16 연산(2,048토큰 SDPA ×8 왕복 `1.71 ms` vs 32T CPU `3.45 ms`, OpenVLA 32,064 전체 어휘 투영 ×8 왕복 `2.43 ms` vs 32T CPU `12.51 ms`)과 CPU 시뮬레이터 + 소형 정책을 직접 제어하는 RL(MAPush·decPLM).
> - **부족한 점(주 연구 장비로 권하기 어려운 5가지 이유):** ① 첫 학습 배치부터 LayerNorm/Conv 역전파 붕괴, ② 역전파·FP32·입력 길이 제약 누락, ③ 컴파일 실패 및 무음(silent) CPU 폴백, ④ `10⁻⁸` 수준의 합산 순서 차이가 닫힌 루프(closed-loop) 성공을 뒤집음, ⑤ 정밀도를 맞추려 재작성한 FP32 소형 정책·물리 엔진은 PCIe ×8에서도 CPU 대비 수십~백 배 이상 느림.

### 연결된 자료 · 대시보드

| 자료 | 내용 |
|---|---|
| **현재 저장소 (공개 GitHub)** | 21종 포팅 코드, 업스트림/TT-Metal 패치 18개, 원클릭 재현(`reproduce.sh`), MARL 영상 3편, 요약 리포트 |
| [**Hugging Face 데이터·모델 카드**](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results) | 공개 검증 파일 **292개(104.41 GB)** — 수치 배열 26,927개, 학습 변화량 20개, rollout 영상 13편, RDT2 110,882행 |
| [**VLA 포팅·학습 대시보드**](https://blackhole-vla-training.dla6415.chatgpt.site/) | [21종 3경로 매트릭스](https://blackhole-vla-training.dla6415.chatgpt.site/native-port#matrix) · [영상 모음(112클립)](https://blackhole-vla-training.dla6415.chatgpt.site/native-port#films) · [오프라인 ZIP(93고유영상)](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/resolve/c53086ffa0de43619e9139156b48d3258a710ba0/handoff/rollout-evidence.zip) |
| [**Research Atlas (장비 판정)**](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/research-verdict) | 1,288 에피소드·커널 실측·×8 지연시간 기반 연구 장비 평가 보고서 |
| [**복원 · 반납 문서**](docs/server-handoff.md) | [서버 없이 자료 복원하기](docs/server-handoff.md) · [전체 재현 안내](docs/reproduce.md) · [changh95 포트 비교](docs/changh95-ports.md) |

**목차:** [1. Tenstorrent에서 부족한 점·한계 총정리](#1-tenstorrentblackhole에서-부족한-점--한계-총정리) · [2. Rollout 영상 16편 바로 보기](#2-rollout-영상-16편-바로-보기) · [3. 모델별 포팅 코드와 결과(21종)](#3-모델별-포팅-코드와-실측-결과-21종) · [4. 포팅 중 수정한 코드와 패치](#4-포팅-중-수정한-코드와-업스트림-패치) · [5. 학습 전후 rollout 개선 검증](#5-학습-후-rollout은-개선됐나) · [6. 21종 외 대규모 추가 실험](#6-21종-외-대규모-추가-실험-rdt2--vla-jepa--tt_isaac--tt_smolvla--td-mpc2) · [7. PCIe ×8 지연시간](#7-pcie-gen5-8-지연시간-실측) · [8. 직접 재현하기](#8-직접-재현하기) · [9. changh95 공개 포트 대조](#9-changh95-공개-포트와-실제-사용한-코드) · [10. 저장소 전체 디렉터리·파일 완전 맵](#10-저장소-전체-디렉터리-및-핵심-파일-완전-안내)

---

## 1. Tenstorrent(Blackhole)에서 부족한 점 · 한계 총정리

측정 기준 환경은 **Blackhole Galaxy(KMD `2.10.0`, PCIe Gen5 ×8/×1)**, **TTNN `0.79.0`/`0.82.0`(SFPI `7.93.0`)**, **PyTorch-XLA `2.9.0` + TT PJRT `1.4.0`**입니다([서버 환경 기록](reports/server-environment.json)).

| 병목 영역 | 실제 발생한 문제 | 우회(Workaround) 및 결과 | 남은 한계 · 근거 |
|---|---|---|---|
| **① 첫 학습 배치부터 커널 붕괴** | • **ACT VAE LayerNorm**: TT-XLA가 `ttnn.batch_norm_training`으로 내리며 scale/bias와 running stats 버퍼를 공유 → 입력 52,224개 전부가 비유한 출력, 첫 KL 손실 **`∞`** (CPU `0.048999`).<br>• **Conv1d/Conv2d `dW` 역전파**: ACT·Diffusion Policy·FlowPolicy에서 TTNN 인덱스 버퍼 **132 B 요청 vs 64 B 상한**으로 중단; 1×1 치환 후에도 다른 Conv에서 L1(`1,395,968 B`) width-slicing 실패.<br>• **TD-MPC2 월드 모델**(9,056 params): 첫 Adam 전부터 기울기 **5,494개 비유한** → 가중치 **9,056/9,056 붕괴**(CPU 0개). | • ACT LayerNorm 20개 + Conv 역전파 21개 교체 → 첫 손실 `0.047992`, 2회 유한 갱신.<br>• Diffusion/FlowPolicy 최종 Conv1d → 시간축 선형 투영 + FP32 쌍별 합산 (가중치차 `3.73×10⁻⁹` / `0`).<br>• TD-MPC2 LayerNorm 3곳 교체 시 3회까지 지연되나 4회차 기울기 `1.83×10²⁶` 폭주로 9,055개 붕괴. | [ACT 진단](experiments/fp32-nov29/kernel-audit/conv/README.md) · [LayerNorm](experiments/port-nov30/device-only-kernels/act_norm.py) · [Conv 대조](experiments/port-nov30/device-only-kernels/policy_compare.py) · [TD-MPC2](experiments/fp32-nov29/kernel-audit/world/README.md) |
| **② 역전파·자료형·입력 형상 누락** | • **TTNN 0.82.0 `FastLut GELU`**: BF16 순전파는 동작하나 `gelu_bw` 커널 미구현 중단.<br>• **`embedding_bw`**: FP32 기울기 거부, BF16도 길이 16 거부.<br>• **융합 SDPA**: TTNN Python은 FP32 거부 & backward 미노출; C++ `tt-train` backward는 `dropout=0`·동일 Q/K 길이 제약.<br>• **`moreh.norm_backward`**: p=2에서 FP32 거부.<br>• **구버전(0.79.0) 역전파 오답**: `prod_bw` 0 포함 행 무음 `0` 출력, `pow_bw`(`x²`) `x≤0`에서 `+∞`.<br>• **SmolVLA bool mask `- 1` 중단**, **MAPush Python 스칼라 → FP64 비교 6개 생성**. | • `Accurate`/`Tanh` GELU 사용, `embedding_bw`는 BF16 길이 32 패딩 + 더미 기울기 0으로 2,048성분 일치.<br>• `prod_bw`·`pow_bw`는 **TTNN 0.82.0**에서 1,024/1,024 수정 확인.<br>• SmolVLA `int64` 캐스팅, MAPush FP32 텐서 상수 교체(각 장치별 수정 전·후 가중치 21/21 비트 일치). | [학습 커널 조사](experiments/fp32-nov29/kernel-survey/training/README.md) · [SmolVLA 수정](experiments/port-nov30/threeway/policies/smol_full.py) · [MAPush 기록](experiments/fp32-nov29/mid/README.md) |
| **③ 컴파일 미지원 · 무음 CPU 폴백** | • **JAX `stablehlo.while` 실패**: π₀ 전체 그래프, Octo 전체 rollout, `svdvals` 컴파일 중단.<br>• **선형대수 실패/폴백**: `cholesky`/`solve`/다변량 정규 `log_prob` `stablehlo.reduce` 실패; `eigvalsh`/`slogdet` Shardy 튜플 오류; `cholesky_ex`/`solve_ex`/`qr`/`solve_triangular` **무음 CPU 폴백**.<br>• **영상 증강 무음 CPU 폴백**: DreamVLA RGB `grid_sampler_2d`·`ROIAlign`·AA bilinear 순·역전파 전부 CPU 폴백; TTNN 직접 호출 시 RGB 3채널 거부.<br>• **Forge/XLA 전체 SmolVLA 컴파일 실패**, **VLA-JEPA Galaxy 코어 격자 초과**. | • π₀ 최종층 64패딩 분리 포트, Octo ScoreActor 부분 포트.<br>• 6×6 Cholesky/삼각풀이 수동 전개(폴백 0, Cholesky 최대오차 `0.00161`, 삼각풀이 최대오차 `2.38×10⁻⁷`).<br>• DreamVLA 32채널 패딩 우회(MAE `0.001480`).<br>• VLA-JEPA 코어 격자 폭 ≤12 패치 적용. | [선형대수 22종](experiments/fp32-nov29/kernel-survey/algebra/README.md) · [π₀ 패딩 포트](experiments/port-nov30/threeway/openpi/padded_readout.py) · [VLA-JEPA 패치](workspace/vla-jepa-rollout/npu/megakernel/grid-placement.patch) |
| **④ 미세 수치·합산 순서의 폐루프 분기** | • **VLA-Adapter**: 첫 관측 MAE `6.61×10⁻⁸` → 73스텝 그리퍼 부호 분기 → 96회 3경로에서 CPU `128`·원본층 `156` 성공 vs FP32 포트 `280` 실패.<br>• **OpenVLA 7B 전체 TTNN**: CPU `77` 성공 vs TTNN `250` 실패(6축 MAE `0.055567`).<br>• **MAPush·decPLM**: 동일 가중치에서 MAPush `169/300` vs `159/300`, decPLM `1/3` vs `0/3`.<br>• **`torch.cumsum` 4확률**: 끝값 `0.99951171875` → 역CDF 범위 이탈 3건.<br>• **RDT2 Qwen2.5-VL**: 14층 V 상대 L2 `1.96%` 누적, 자체 TTML vs 공개 worker 위치차 `5.300 mm`. | • VLA-Adapter CPU 합산 순서를 NPU와 통일 시 행동·영상 해시 100% 일치.<br>• `cumsum`은 순차 덧셈 또는 TTNN 0.82 네이티브 누적합으로 4,096/4,096 일치. | [VLA-Adapter 4경로](experiments/port-nov30/threeway/heads/adapter_roll.py) · [RDT2 검토](reports/rdt2-qwen-review/ISSUE_REPORT_ko.txt) |
| **⑤ PCIe ×8 지연시간 역전 · 물리 엔진 한계** | • **MAPush 상위 정책(배치 1, FP32)**: CPU **`0.3684 ms`** vs ×8 왕복 **`20.4636 ms`** (~55× 느림).<br>• **ACT 출력층 FP32 SGD**: CPU **`1.8017 ms`** vs ×8 상주 `30.3095 ms` / 왕복 `41.1395 ms`.<br>• **OpenVLA 전체 어휘 정밀도 비용**(별도 Torch-XLA/FP32 정밀도 대조): 기본 `1.32초` vs FP32 벡터 `25.27초`(19.2×; TTNN 0.82 가중치 상주 ×8 마이크로벤치는 섹션 7 참조).<br>• **Blackhole 물리 엔진(`tt_isaac`)**: FP64 Double-Double 최적화 후에도 NPU **`67.2–71.8 env-step/s`** vs CPU **`10,129–11,919 env-step/s`** (~140–177× 느림). | • 2,048토큰 BF16 SDPA(`1.71 ms`), OpenVLA 32,064 어휘 투영(`2.43 ms`), 2,048² 행렬곱(`7.16 ms`) 등 대형 연산은 ×8 왕복이 CPU 대비 2~7.5× 빠름. | [×8 Attention](experiments/fp32-nov29/latency-x8/attention/README.md) · [×8 MAPush](experiments/fp32-nov29/latency-x8/policy/README.md) · [tt_isaac](workspace/workspace/tt_isaac) |

> [!NOTE]
> **NPU 자체 문제와 분리해야 할 외부 의존성·원본 자산 이슈:** `flash_attn` 강제 import(GR00T N1.5, RL4VLA, VLA-RFT), Ray 장치 등록기 Blackhole 미인식(RLinf-VLA), Isaac Gym 카메라 CUDA 컨텍스트 오류(HumanVLA·MAPush), 업스트림 가중치 누락/404(DexVLA Stage 1 최종층, EdgeVLA S3 404, HumanVLA HSSD 401).

---

## 2. Rollout 영상 16편 바로 보기

아래 16편은 GitHub 페이지에서 바로 재생됩니다. 영상별 조건과 SHA-256은 [VLA·조작 정책 13편](reports/rollout-videos.csv) 및 [MAPush·decPLM 3편](reports/marl-videos.csv)에서 확인할 수 있습니다.

### 대표 영상 (바로 재생)

**① Diffusion Policy · PushT** — 왼쪽 CPU 원본, 오른쪽 마지막 Conv1d FP32 NPU 포트. 시드 42에서 양쪽 모두 **199스텝 성공(보상 1.0)**. ([NPU 코드](experiments/port-nov30/device-only-kernels/diffusion_bridge/worker.py) · [재현 코드](scripts/pusht.py))

https://github.com/user-attachments/assets/44eb2a6b-96ea-4a2b-98ad-ed6666d6a40e

**② MAPush · 다중 로봇 협동 밀기** — 위 CPU 평가(1,002스텝 시간 초과), 아래 Blackhole FP32 평가(967스텝 성공). 결과가 갈린 시드 0 환경 2 사례이며, 전체 300개 초기 상태에서는 CPU **169/300**, NPU **159/300**입니다. ([영상 생성 코드](experiments/fp32-nov29/mid/paired_video.py) · [원본 MP4](media/mapush-seed0-env2.mp4))

https://github.com/user-attachments/assets/73536af9-f933-4542-8aa7-bf1c46d99eb0

### 모델별 전체 Rollout 영상 (14편)

<details open>
<summary><strong>π₀ · LIBERO Object — 같은 초기 상태에서 5개 경로 모두 성공 (5편)</strong></summary>

- **코드:** [NPU 최종층 포트](experiments/port-nov30/threeway/openpi/rollout_device.py) · [closed-loop 평가](experiments/port-nov30/threeway/openpi/closed_loop.py)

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
<summary><strong>Octo-Small · LIBERO Object — CPU와 NPU 모두 280스텝 시간 초과 (2편)</strong></summary>

- **코드:** [NPU ScoreActor 워커](experiments/port-nov30/threeway/policies/octo_score_worker.py) · [closed-loop 평가](experiments/port-nov30/threeway/policies/octo_closed_loop.py)

**CPU 정책, 280스텝 제한 도달**

https://github.com/user-attachments/assets/8245186b-bcb1-4223-9dc8-4e6c2c5927ca

**NPU ScoreActor 부분 포팅, 280스텝 제한 도달**

https://github.com/user-attachments/assets/a2f295d8-8413-45e0-92ce-48ea5b696a47

</details>

<details>
<summary><strong>ACT · ALOHA Transfer Cube — 시드 42에서 세 가중치 모두 300스텝 실패 (3편)</strong></summary>

- **코드:** [전체 정책 rollout](experiments/fp32-nov29/tasks/act_full_roll.py) · [원본 평가](experiments/port-nov30/device-only-kernels/act_original_roll.py)

**배포 가중치 · 원본 CPU와 NPU 포팅 모두 300스텝에서 실패**

https://github.com/user-attachments/assets/db447105-5286-4f29-8784-c5528f3ec9d8

**CPU 학습 가중치 · 원본 CPU와 NPU 포팅 모두 300스텝에서 실패**

https://github.com/user-attachments/assets/e84a455c-2899-48a6-a6d9-c6a46a121d02

**NPU 학습 가중치 · 원본 CPU와 NPU 포팅 모두 300스텝에서 실패**

https://github.com/user-attachments/assets/ca5e67c2-b90a-4727-8295-1aac99687343

</details>

<details>
<summary><strong>FlowPolicy · Adroit Hammer — 시드 42·43에서 CPU와 NPU 모두 200스텝 실패 (2편)</strong></summary>

- **코드:** [NPU 워커](experiments/port-nov30/device-only-kernels/flow_bridge/worker.py) · [원본 평가](experiments/port-nov30/device-only-kernels/flow_original_roll.py) · [포트 평가](experiments/port-nov30/regression/flow_roll.py)

**시드 42 · 원본 CPU와 포팅 정책 모두 200스텝에서 실패**

https://github.com/user-attachments/assets/36dbd23a-ee67-446f-9946-2f3f8c24df10

**시드 43 · 원본 CPU와 포팅 정책 모두 200스텝에서 실패**

https://github.com/user-attachments/assets/4a70940a-ad2c-440e-9419-6305dfb70e9c

</details>

<details>
<summary><strong>decPLM · 양팔 협동 운반 — 시드 42100에서 두 정책 모두 700스텝 실패 (2편)</strong></summary>

CPU PhysX가 기록한 상태를 렌더링했습니다. 세 시드와 다섯 학습·평가 조합 전체에서는 **4/15**회가 자체 들기·이동 기준을 충족했습니다. ([성공 판정 코드](experiments/fp32-nov29/decplm/score_fp32.py) · [원본 MP4 폴더](media))

**CPU 학습 · CPU 정책 평가** ([`media/decplm-cpu--cpu-42100.mp4`](media/decplm-cpu--cpu-42100.mp4))

https://github.com/user-attachments/assets/38827ecc-2d9f-4aa7-8f86-9ec542b78a15

**NPU 학습 · NPU 정책 평가** ([`media/decplm-tt-xla--tt-xla-42100.mp4`](media/decplm-tt-xla--tt-xla-42100.mp4))

https://github.com/user-attachments/assets/51630eed-96b6-46b4-a0f6-994eb2e16915

</details>

- **원본 다운로드:** [조작 정책 영상 13편(HF)](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/tree/main/rollouts) · [MAPush·decPLM 영상 3편(`media/`)](media) · [웹 클립 112편 갤러리](https://blackhole-vla-training.dla6415.chatgpt.site/native-port#films) · [오프라인 전체 영상 ZIP](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/resolve/c53086ffa0de43619e9139156b48d3258a710ba0/handoff/rollout-evidence.zip)

---

## 3. 모델별 포팅 코드와 실측 결과 (21종)

### 3.1 동일 가중치 Rollout 비교 (8종)

같은 가중치와 초기 상태에서 정책을 실행했습니다. **성공/시행** 뒤의 정수는 종료 스텝이며, 물리 시뮬레이션은 CPU에서 실행했습니다. **원본층**은 원래 프레임워크 연산을 NPU에서 실행한 경우, **포트**는 직접 작성한 FP32 연산입니다.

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

<details>
<summary>8종의 가중치·시드와 rollout 실행 코드 상세</summary>

- **MAPush:** CPU 학습 가중치로 동일 초기 상태 300개 평가. **decPLM:** CPU 학습 가중치·PhysX 시드 3개, 자체 들기·10 cm 이동 기준. [MAPush 평가](experiments/fp32-nov29/mid/author_updated.py) · [decPLM 평가](experiments/fp32-nov29/decplm/rollout.py) · [성공 판정](experiments/fp32-nov29/decplm/score_fp32.py)
- **VLA-Adapter:** Object-Pro 최종층 96회 갱신 후 LIBERO Object 초기 상태 0 비교. **π₀·Octo:** LIBERO Object 초기 상태 0. [VLA-Adapter](experiments/port-nov30/threeway/heads/adapter_roll.py) · [π₀](experiments/port-nov30/threeway/openpi/closed_loop.py) · [Octo](experiments/port-nov30/threeway/policies/octo_closed_loop.py)
- **Diffusion Policy:** PushT 시드 42(양쪽 최고 보상 1.0). **ACT:** ALOHA Transfer Cube 시드 42(양쪽 최고 보상 2.0). **FlowPolicy:** Adroit Hammer 시드 42·43. [PushT](scripts/pusht.py) · [ACT 원본](experiments/port-nov30/device-only-kernels/act_original_roll.py) · [FlowPolicy 원본](experiments/port-nov30/device-only-kernels/flow_original_roll.py) · [포트 평가](experiments/port-nov30/regression/flow_roll.py)

</details>

### 3.2 VLA 행동층(10종)과 오프라인 RL 포트(3종)

**출력 오차**는 동일 입력에서 CPU 기준과 FP32 포팅층 출력의 최대 절대차입니다. 전체 21종 3경로 CSV는 [`reports/model-comparison.csv`](reports/model-comparison.csv)와 [`reports/model-metrics.csv`](reports/model-metrics.csv)에서 확인할 수 있습니다.

| 모델 | 분류 | 포팅 코드와 범위 | 측정 결과 |
|---|---|---|---|
| **OpenVLA 7B** | VLA | [행동 토큰 256행 갱신](experiments/port-nov30/threeway/rl/open_update.py) | 전체 어휘 CE 손실 CPU·포트 모두 **6.351371**. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/openvla.json) |
| **OpenVLA-OFT** | VLA | [마지막 4096→7 선형층](experiments/port-nov30/threeway/heads/fixed.py) | 출력 오차 **5.66×10⁻⁷**. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/openvla-oft.json) |
| **MergeVLA** | VLA | [4전문가 병합 마지막 896→7 선형층](experiments/port-nov30/threeway/heads/fixed.py) | 출력 오차 **2.76×10⁻⁷**. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/mergevla.json) |
| **HumanVLA** | VLA | [카메라·언어 actor 최종층](experiments/port-nov30/threeway/policies/human_full.py) | 원본 NPU 카메라 추론 CPU 대비 최대차 **0.001828**; 포팅층 오차 **1.79×10⁻⁷**. 원래 가구 이동 미측정. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/humanvla.json) |
| **GR00T N1.5** | VLA | [LIBERO `CategorySpecificLinear`](experiments/port-nov30/threeway/policies/compare.py) | 출력 오차 **1.55×10⁻⁶**. NVIDIA 베이스 [로더 기록(`flash_attn` 오류)](experiments/port-nov30/threeway/groot-full/README.md) · [층 측정값](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/groot.json) |
| **Diffusion-VLA** | VLA | [U-Net 조건 입력층·샘플링 경로](experiments/port-nov30/threeway/policies/dex_author.py) | 수정 CPU와 혼합 포트 샘플 최대차 **6.32×10⁻⁶** (층 오차 **1.19×10⁻⁶**). 원래 실물 과제 미측정. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/divla.json) |
| **DexVLA** | VLA | [Stage 1 ScaleDP 최종층·샘플링 경로](experiments/port-nov30/threeway/policies/dex_author.py) | 수정 CPU와 혼합 포트 샘플 최대차 **1.49×10⁻⁶** (층 오차 **2.09×10⁻⁷**). 누락 최종층 초기화. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/dexvla.json) |
| **EdgeVLA** | VLA | [초기화한 시각 투영층](experiments/port-nov30/regression/edge_train.py) | 출력 오차 **2.03×10⁻⁶**. 공개 가중치 404로 원 정책 성공률 미측정. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/edgevla.json) |
| **SmolVLA** | VLA | [행동 expert 선형층](experiments/port-nov30/threeway/policies/compare.py) · [전체 정책 마스크 수정](experiments/port-nov30/threeway/policies/smol_full.py) | expert 층 오차 **1.19×10⁻⁶**; 마스크 수정 후 전체 손실 CPU `1.932294` / NPU `1.914286`. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/smolvla.json) |
| **DreamVLA** | VLA | [CPU 백본 + NPU DiT 최종층](experiments/port-nov30/threeway/policies/dream_full.py) | 층 오차 **1.25×10⁻⁶**; 1회 갱신 후 최종층 가중치 CPU 일치. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/dreamvla.json) |
| **RL4VLA** | 오프라인 RL | [오프라인 PPO actor·critic](experiments/port-nov30/threeway/rl/rl_resident.py) | 갱신 직전 손실 CPU **0.2479229** / 포트 **0.2479210** (원본 NPU `0.597688`). [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/rl4vla.json) |
| **VLA-RFT** | 오프라인 RL | [오프라인 GRPO 행동층](experiments/port-nov30/threeway/rl/rl_resident.py) | 갱신 직전 손실 CPU **0** / 포트 **−2.38×10⁻⁷** (원본 NPU `0.090355`). 월드 모델 미검증. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/vla-rft.json) |
| **RLinf-VLA** | 오프라인 RL | [오프라인 GRPO 행동층](experiments/port-nov30/threeway/rl/rl_resident.py) | 갱신 직전 손실 CPU **0** / 포트 **−2.38×10⁻⁷**. 원본 Ray 워커 Blackhole 미인식 중단. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/native/rlinf-vla.json) |

- 오프라인 RL 공통 진입점: [저자 손실 실행](experiments/port-nov30/threeway/rl/native_rl.py) · [온라인 학습 진입점 검사](experiments/port-nov30/threeway/rl/author_probe.py)

---

## 4. 포팅 중 수정한 코드와 업스트림 패치

- **ACT 첫 배치 KL 손실 `∞` 수정:** LayerNorm 20개의 평균·분산을 FP32 쌍별 합산으로 교체하자 NPU 첫 총손실이 `∞ → 0.047992`(CPU `0.048999`)로 회복. [LayerNorm 구현](experiments/port-nov30/device-only-kernels/act_norm.py) · [3경로 대조](experiments/port-nov30/device-only-kernels/full.py) · [커널 감사](experiments/fp32-nov29/kernel-audit/conv/README.md)
- **Diffusion Policy · FlowPolicy 최종 Conv1d 역전파 수정:** `132 B > 64 B` 인덱스 버퍼 중단 → 시간축 1×1 합성곱을 선형 투영 + FP32 쌍별 합산으로 교체. CPU 대비 갱신 가중치 최대차 PushT `3.73×10⁻⁹`, Hammer `0`. [원본·포트 대조](experiments/port-nov30/device-only-kernels/policy_compare.py)
- **MAPush FP32 그래프의 FP64 비교 6개 제거:** Huber/clamp의 Python 스칼라를 입력과 동일 dtype 텐서 상수로 교체 후 1,600샘플 10회 PPO/Adam 재실행 → 각 장치(CPU·NPU 각각)에서 수정 전·후 최종 가중치 **21/21 비트 일치**. [수정 전](experiments/fp32-nov29/mid/diagnostic/pilot_resident_ppo.py) · [수정 후](experiments/fp32-nov29/mid/resident_ppo.py) · [실행 기록](experiments/fp32-nov29/mid/README.md)
- **SmolVLA 불리언 마스크 오류 수정:** bool 텐서 `- 1` 중단 → `int64` 캐스팅 후 `cumsum` 수행, 전체 정책 순전파 + 최종층 SGD 1회 통과. [마스크 수정 코드](experiments/port-nov30/threeway/policies/smol_full.py)
- **VLA-Adapter 합산 순서 규명:** 동일 가중치에서 CPU `128` 성공 · 원본층 NPU `156` 성공 vs FP32 포트 `280` 실패 → CPU 대조군에 NPU와 동일한 합산 순서를 적용하자 NPU 포트와 **동일한 행동열**로 280스텝 실패. [4경로 구현](experiments/port-nov30/threeway/heads/adapter_roll.py) · [비교 영상](https://blackhole-vla-training.dla6415.chatgpt.site/clips/native/adapter-threeway.mp4)
- **π₀ JAX 그래프 컴파일 우회:** 전체 FP32 그래프는 `stablehlo.while` 변환 중단 → 최종 투영층을 64패딩 분리 포팅해 CPU 대비 갱신 가중치차 **`0`**. [최종층 구현](experiments/port-nov30/threeway/openpi/padded_readout.py)
- **업스트림 및 SDK 패치 전체 (18개 패치 파일):**
  - **VLA-JEPA Galaxy 패치:** 비전·언어·행동 커널 코어 격자 폭 ≤12 제한([diff](workspace/vla-jepa-rollout/npu/megakernel/grid-placement.patch) · [실행 스크립트](workspace/vla-jepa-rollout/npu/megakernel/start-galaxy.sh))
  - **TT-Metal & TTML 런타임 패치:** [`patches/tt-metal-36dc937/`](patches/tt-metal-36dc937/local_changes.patch) · [`patches/tt-metal-825e70b/openvla-pi0.patch`](patches/tt-metal-825e70b/openvla-pi0.patch) · [`patches/workspace/state/rdt2/metal-runtime-36dc937/`](patches/workspace/state/rdt2/metal-runtime-36dc937) (Qwen2.5-VL, autograd, cross_entropy_bw, adamw, binary_ops 등 13개 패치)
  - **모델 패치:** [decPLM 보상 함수 인자 수정](patches/workspace/workspace/Decentralized-Pinch-Lift-Move/drail_extensions/drail_extensions/research_bikram/mdp/rewards.py.patch) · [RDT2 학습 코드 수정](patches/workspace/workspace/RDT2/train.py.patch)

---

## 5. 학습 후 rollout은 개선됐나

**평가 장치를 고정하고 학습 전·후 가중치만 교체**해 같은 초기 상태에서 비교했습니다.

| 모델 · 학습한 부분 | 평가 장치 | 학습 전 → 후 성공/시행 | 관찰과 영상 |
|---|---|---:|---|
| **VLA-Adapter** · 최종층 256회 | CPU | **4/5 → 5/5** | 초기 상태 4 새로 성공(`280실패 → 137성공`). CPU·NPU 학습 가중치 6,279개 비트 일치. [전 영상](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-5-before.mp4) · [후 영상](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-5-after.mp4) · [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/adapter-256.json) |
| **Octo-Small** · 보정층 2회 | NPU | **1/3 → 2/3** | 초기 상태 2가 시간 초과 → 224스텝 성공. [전 영상](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-1-before.mp4) · [후 영상](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-1-after.mp4) · [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/expert-summary.json) |
| **Octo-Small** · 보정층 128회 | CPU / NPU | CPU **2/3 → 0/3**<br>NPU **1/3 → 0/3** | 보류 시연 10개 중 9개 행동 오차 감소에도 rollout 성공 하락(2회 실험과 훈련 데이터·배치 상이). [전 영상](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-2-before.mp4) · [후 영상](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-2-after.mp4) |
| **GR00T N1.5** · LIBERO 보정층 2회 | CPU | **3/3 → 2/3** | 훈련 손실 `0.019144 → 0.012917` 감소. [전 영상](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-4-before.mp4) · [후 영상](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-4-after.mp4) |
| **OpenVLA 7B** · 행동 토큰 출력층 96회 | CPU | **1/1 → 1/1** | 같은 과제 `82 → 85스텝`. [전 영상](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-6-before.mp4) · [후 영상](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-6-after.mp4) · [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/openrl-summary.json) |

- **MAPush 중간 정책(학습 장치만 교체 · CPU 300환경 평가):** CPU 학습 **169/300**, NPU 학습 **163/300** (CPU학습만 성공 16, NPU학습만 성공 10). ([비교표](reports/model-comparison.csv))

<details>
<summary><strong>나머지 모델의 학습 전후 rollout 및 원 논문 과제 미측정 사례</strong></summary>

| 모델 | 같은 평가 조건 결과 | 실험 범위 |
|---|---|---|
| **OpenVLA-OFT** | CPU **1/1 → 1/1** (`160 → 169`스텝) | 7B 정책 마지막 회귀층 학습. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/vla-learning-controls.json) |
| **MergeVLA** | CPU **1/1 → 1/1** (`176 → 272`스텝) | 4전문가 병합 정책 마지막 층 학습. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/vla-learning-controls.json) |
| **SmolVLA** | CPU **0/1 → 0/1** | 행동 expert 갱신 후에도 실패. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/expert-summary.json) |
| **DreamVLA** | CPU **1/1 → 1/1** (`151 → 140`스텝) | 저자 평가 절차 종료 기록 기준. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/expert-summary.json) |
| **RL4VLA · VLA-RFT · RLinf-VLA** | 각 공통 LIBERO **1/1 → 1/1** (82스텝) | 오프라인 행동층 갱신; 원 논문 온라인 RL·월드 모델 미측정. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/openrl-summary.json) |
| **Diffusion-VLA · DexVLA** | 각 대체 ALOHA CPU **0/1 → 0/1** (300스텝) | 완성 정책/최종층 가중치 미확보; 원래 실물 과제 미측정. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/other-vlas.json) |
| **EdgeVLA** | 대체 디코더 CPU **0/1 → 0/1** (280스텝) | 저자 체크포인트 404로 초기화 투영층 사용. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/other-vlas.json) |
| **HumanVLA** | 원래 가구 이동 **미측정** | CPU PhysX 자세 추적 시작 5프레임 관절 오차 **0.301507 → 0.299642 rad**. [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/other-vlas.json) |

</details>

---

## 6. 21종 외 대규모 추가 실험 (RDT2 · VLA-JEPA · `tt_isaac` · `tt_smolvla` · TD-MPC2)

이 공개 저장소에는 21종 핵심 비교 외에도 아래 6개 대규모 트랙의 코드와 리포트가 함께 들어 있습니다.

| 트랙 | 실험 내용 및 실측 결과 | 코드 · 리포트 |
|---|---|---|
| **RDT2-FM / VQ + Qwen2.5-VL 검토** | • 자체 TTML/TTNN 구현 + 단독 TTNN(`ttest/rdt2-tenstorrent`, 스테레오 112²/384² MAE `0.00043`/`0.00045`, ALOHA 600스텝 NPU 관측 재계산 12,000개 통과, 양쪽 보상 0/4) + `changh95/rdt2-base-p150` 실측(위치 최대차 공개 worker `0.502 mm` vs 자체 TTML `5.526 mm`, 직접차 `5.300 mm`).<br>• Qwen2.5-VL 14층 검토: 상대 L2 Q `0.99%`, K `0.59%`, V `1.96%`(최대 절대차 `0.371`).<br>• 실험 보고서 796개 · 110,882행 측정치 수록. | [`workspace/workspace/RDT2/tenstorrent`](workspace/workspace/RDT2/tenstorrent) · [`workspace/workspace/ttest/rdt2-tenstorrent`](workspace/workspace/ttest/rdt2-tenstorrent/README.md) · [`reports/rdt2-qwen-review/ISSUE_REPORT_ko.txt`](reports/rdt2-qwen-review/ISSUE_REPORT_ko.txt) · [`reports/rdt2-measurements.csv.gz`](reports/rdt2-measurements.csv.gz) · [`experiments/rdt-paper-cpu`](experiments/rdt-paper-cpu) · [`experiments/rdt2-assets`](experiments/rdt2-assets) |
| **VLA-JEPA (Galaxy 패치 & 학습)** | • Galaxy 코어 격자 폭 ≤12 패치 적용 후 LIBERO 4개 suite task 0에서 CPU·NPU 모두 **4/4**, task 1에서 NPU **3/4**(Goal 에피소드 CPU `167스텝` 성공 vs NPU `300스텝` 실패).<br>• Teacher-flow 학습(CPU vs NPU) 비교 및 체크포인트 복원 도구 포함. | [`workspace/vla-jepa-rollout`](workspace/vla-jepa-rollout) · [`workspace/vla-jepa-training`](workspace/vla-jepa-training) · [`reports/changh95-comparison.json`](reports/changh95-comparison.json) |
| **`tt_isaac` (Blackhole 물리 엔진 포트)** | • **2,117개 파일** 규모의 MuJoCo/Isaac 물리 시뮬레이터 포팅(Broadphase, Native CCD, TGS, Newton, FP64 Double-Double Cholesky/SFPU, L1 상주 그룹 분해).<br>• 160개 SPD 시스템과 64×16 궤적에서 정확도 통과했으나 NPU **`67.2–71.8 env-step/s`** vs CPU **`10,129–11,919 env-step/s`** (비율 `0.0056–0.0071×`). | [`workspace/workspace/tt_isaac`](workspace/workspace/tt_isaac) |
| **`tt_smolvla` (4칩 물리제약 LIBERO 사후학습)** | • `lerobot/smolvla_base` VLM 동결 + 4칩 1×4 메시 하이브리드 TT-NN/CPU로 MuJoCo 10스텝 궤적 제약(관절·EEF VJP) 포함 **1,000스텝** 사후학습.<br>• **400회 실제 폐루프 평가**(Spatial·Object·Goal·Long 각 100회): 총 **0/400 (0%)** 성공, 총 평가 7시간 27분 18초(배치 20개 행동 청크 1회 예측 평균 `38.742초`, p95 `40.997초`, 10스텝마다 재계획). | [`workspace/workspace/tt_smolvla`](workspace/workspace/tt_smolvla) |
| **TD-MPC2 월드 모델 & 커널 조사** | • HumanoidBench TD-MPC2(9,056 params) 3스텝 언롤에서 첫 Adam 전 기울기 5,494개 비유한, LayerNorm 3곳 교체 후 4회차 폭주.<br>• 선형대수 22종(`cholesky`/`svdvals`/`cumsum`) 및 TTNN 0.79 vs 0.82 학습 커널(`embedding_bw`, `gelu_bw`, `prod_bw`, `pow_bw`, SDPA) 실측. | [`experiments/fp32-nov29/kernel-audit/world/README.md`](experiments/fp32-nov29/kernel-audit/world/README.md) · [`experiments/fp32-nov29/kernel-survey/algebra/README.md`](experiments/fp32-nov29/kernel-survey/algebra/README.md) · [`experiments/fp32-nov29/kernel-survey/training/README.md`](experiments/fp32-nov29/kernel-survey/training/README.md) |
| **MAPush Adam 위치 고정 대조** | • 동일 고정 기울기 10에포크 CPU vs XLA Adam 240행 대조(1에포크 policy 최대차 `2.98×10⁻⁸`). | [`experiments/marl-nov27/adam_control/fixed_adam.py`](experiments/marl-nov27/adam_control/fixed_adam.py) · [`reports/mapush-adam-epochs.csv`](reports/mapush-adam-epochs.csv) |

---

## 7. PCIe Gen5 ×8 지연시간 실측

호스트 입력 준비부터 결과 회수까지의 **중앙값(p50)**(단위 **ms**, 낮을수록 빠름)입니다.

| 측정한 연산 | CPU | Blackhole Gen5 ×8 상주 | Blackhole Gen5 ×8 왕복 | Blackhole Gen5 ×1 왕복 |
|---|---:|---:|---:|---:|
| **MAPush 상위 정책** · 배치 1 · FP32 곱셈·쌍별 합산 (1T CPU) | **0.3684** | 미측정 | 20.4636 | 20.6406 |
| **ACT 출력층 SGD 1회** · 100스텝 · FP32 (1T CPU) | **1.8017** | 30.3095 | 41.1395 | 41.1147 |
| **Causal SDPA BF16 · 64토큰** (4T CPU) | **0.0933** | 0.0537 | 0.2071 | 0.2293 |
| **Causal SDPA BF16 · 2,048토큰** (4T CPU; 32T `3.450 ms`) | 16.3033 | **0.3845** | **1.7081** | 3.5142 |
| **OpenVLA 전체 어휘 투영 32,064** (4T CPU; 32T `12.506 ms`) | 37.0606 | **1.3176** | **2.4252** | 3.6921 |
| **FP32 정방 행렬곱 2,048×2,048** (4T CPU) | 54.1235 | **0.3170** | **7.1602** | 18.4289 |

- **16 MiB 연속 복사 실효 대역폭:** H→D ×1 `3.22 GB/s` / ×8 **`24.86 GB/s`**, D→H ×1 `3.13 GB/s` / ×8 **`22.72 GB/s`**.
- [MAPush 원시 CSV](reports/mapush-pcie-x8-latency.csv) · [Attention ×8/×1 실측 및 PCIe 증명](experiments/fp32-nov29/latency-x8/attention/README.md) · [MAPush ×8/×1 실측](experiments/fp32-nov29/latency-x8/policy/README.md)

---

## 8. 직접 재현하기

Linux에서 Git, FFmpeg, Python 3.12를 준비하세요. 아래 명령은 공개 가중치·시연 데이터를 받아 PushT 최종층을 CPU에서 2회 학습하고 새 rollout을 생성합니다(기준: **199스텝 성공, 최고 보상 1.0**).

```bash
git clone https://github.com/dla020501/tenstorrent-robotics-workspace.git
cd tenstorrent-robotics-workspace
./scripts/reproduce.sh pusht-cpu --strict --out reproduced/pusht-cpu
```

| 확인할 내용 | 저장소 루트에서 실행 |
|---|---|
| README 영상 16편의 SHA-256·프레임 수·길이 검증 | `./scripts/reproduce.sh videos` |
| ACT 배포 정책 새 CPU rollout (`--strict`) | `./scripts/reproduce.sh act-release --strict` |
| π₀·Octo 기록 행동으로 LIBERO 시뮬레이션 재실행 | `./scripts/reproduce.sh pi0-cpu` 또는 `./scripts/reproduce.sh octo-port` |
| MAPush·decPLM 기록 종료 상태 및 성공 횟수 재채점 | `./scripts/reproduce.sh mapush-scores` 또는 `./scripts/reproduce.sh decplm-scores` |
| VLA 7종 층 기울기 / changh95 포트 오차 재계산 | `./scripts/reproduce.sh gradients-cpu` 또는 `./scripts/reproduce.sh changh95-check` |

- [Blackhole ×8 장치 확인과 실행 명령](docs/reproduce.md#blackhole에서-실행하기) · [전체 설치·재현 안내](docs/reproduce.md) · [실행 런처(`scripts/reproduce.sh`)](scripts/reproduce.sh) · [재현 검증 기준 JSON](reports/reproduction-checks.json)

---

## 9. `changh95` 공개 포트와 실제 사용한 코드

| 모델 | 실제 사용한 코드 | 공개 포트와 대조한 결과 |
|---|---|---|
| **GR00T N1.5** | 공개 포트의 CPU FP32 참조 구현 실행(위 학습 표는 별도 LIBERO 보정층) | 공개 CPU 구현 vs NVIDIA FP32 기준 최대차 **0.00000119 rad** (로컬 NPU 전체 실행 0회) |
| **π₀ / π₀.₅** | 위 π₀ 영상 5편은 원본 openpi JAX; 공개 π₀.₅는 별도 CPU 참조 실행 | 동일 관측 24개 CPU 출력 vs 배포자 단일 칩 NPU 평균 상관계수 **0.999862** (8칩 **0.999963**) |
| **OpenVLA · SmolVLA** | Tenstorrent 조직 `tt-metal` TTNN 구현 사용 | 동일 이름의 `changh95` 전용 배포판 미확인, 직접 비교 미측정 |
| **RDT2-FM** (21종 외) | 공개 worker와 자체 TTML을 실제 NPU에서 비교 | TwoArmLift 0/3; UR5e 예측 위치 최대차 공개 worker↔자체 TTML **5.300 mm**. [기록](reports/rdt2-measurements.csv.gz) |
| **VLA-JEPA** (21종 외) | 공개 p150 포트에 Galaxy 코어 격자 패치 적용 | LIBERO 4개 suite task 0 CPU·NPU **4/4**; task 1 Goal **CPU 167성공 vs NPU 300실패** |

- [21종별 포트 출처·가중치·실행 코드 상세](docs/changh95-ports.md) · [비교값·소스 해시](reports/changh95-comparison.json) · [재검산 스크립트](scripts/check_changh95.py)

---

## 10. 저장소 전체 디렉터리 및 핵심 파일 완전 안내

이 공개 저장소 최상위의 모든 디렉터리(9개)와 핵심 파일을 누락 없이 정리했습니다.

| 최상위 디렉터리 | 규모 | 수록된 모든 구성 요소와 역할 |
|---|---:|---|
| [`docs/`](docs) | 3파일 | [`reproduce.md`](docs/reproduce.md)(CPU·Blackhole 재현 가이드) · [`changh95-ports.md`](docs/changh95-ports.md)(공개 포트 전수 대조) · [`server-handoff.md`](docs/server-handoff.md)(서버 없이 전체 복원 안내) |
| [`experiments/`](experiments) | 9폴더 (1,285파일) | [`fp32-nov29/`](experiments/fp32-nov29)(508: `mid`, `upper`, `decplm`, `policies-b/c`, `tasks`, `kernel-audit`, `kernel-survey`, `latency-x8`) · [`port-nov30/`](experiments/port-nov30)(280: `threeway`, `device-only-kernels`, `demo`, `expert`, `openrl`, `regression`) · [`marl-nov25/`](experiments/marl-nov25)(140) · [`vla7/`](experiments/vla7)(105) · [`rdt2-assets/`](experiments/rdt2-assets)(94) · [`marl-nov27/`](experiments/marl-nov27)(88: `adam_control/fixed_adam.py`) · [`vla-web-replays/`](experiments/vla-web-replays)(63) · [`rdt-paper-cpu/`](experiments/rdt-paper-cpu)(4) · [`ttest-fresh/`](experiments/ttest-fresh)(3) |
| [`media/`](media) | 3파일 | [`mapush-seed0-env2.mp4`](media/mapush-seed0-env2.mp4) · [`decplm-cpu--cpu-42100.mp4`](media/decplm-cpu--cpu-42100.mp4) · [`decplm-tt-xla--tt-xla-42100.mp4`](media/decplm-tt-xla--tt-xla-42100.mp4) |
| [`patches/`](patches) | 18파일 | [`tt-metal-36dc937/`](patches/tt-metal-36dc937/local_changes.patch)(2) · [`tt-metal-825e70b/openvla-pi0.patch`](patches/tt-metal-825e70b/openvla-pi0.patch) · [`workspace/state/rdt2/metal-runtime-36dc937/`](patches/workspace/state/rdt2/metal-runtime-36dc937)(Qwen2.5-VL·TTML 13개 패치) · [decPLM rewards 패치](patches/workspace/workspace/Decentralized-Pinch-Lift-Move/drail_extensions/drail_extensions/research_bikram/mdp/rewards.py.patch) · [RDT2 train.py 패치](patches/workspace/workspace/RDT2/train.py.patch) |
| [`reports/`](reports) | 25파일 | 핵심 비교·수치([`model-comparison.csv`](reports/model-comparison.csv), [`model-metrics.csv`](reports/model-metrics.csv), [`rdt2-measurements.csv.gz`](reports/rdt2-measurements.csv.gz), [`mapush-pcie-x8-latency.csv`](reports/mapush-pcie-x8-latency.csv), [`mapush-adam-epochs.csv`](reports/mapush-adam-epochs.csv)), 영상 메타([`rollout-videos.csv`](reports/rollout-videos.csv), [`marl-videos.csv`](reports/marl-videos.csv)), 재현/행동 아카이브([`reproduction-checks.json`](reports/reproduction-checks.json), [`act-actions.json.gz`](reports/act-actions.json.gz), [`act-aloha-seed42.json`](reports/act-aloha-seed42.json), [`pusht-seed42.json`](reports/pusht-seed42.json), [`libero-actions.json.gz`](reports/libero-actions.json.gz), [`flow-hammer.json.gz`](reports/flow-hammer.json.gz), [`mapush-terminal-records.json.gz`](reports/mapush-terminal-records.json.gz), [`decplm-physx-measurements.json.gz`](reports/decplm-physx-measurements.json.gz), [`vla-layer-observations.npz`](reports/vla-layer-observations.npz), [`vla-layer-references.json`](reports/vla-layer-references.json), [`vla-rft-entry-20261124.txt`](reports/vla-rft-entry-20261124.txt)), changh95/환경([`changh95-comparison.json`](reports/changh95-comparison.json), [`changh95-local-actions.npz`](reports/changh95-local-actions.npz), [`server-environment.json`](reports/server-environment.json), [`server-handoff-verification.json`](reports/server-handoff-verification.json)), RDT2 검토([`rdt2-qwen-review/`](reports/rdt2-qwen-review/ISSUE_REPORT_ko.txt) 3파일) |
| [`scripts/`](scripts) | 19파일 | [`reproduce.sh`](scripts/reproduce.sh) · [`pusht.py`](scripts/pusht.py) · [`act_aloha.py`](scripts/act_aloha.py) · [`libero_replay.py`](scripts/libero_replay.py) · [`flow_replay.py`](scripts/flow_replay.py) · [`flow-replay.sh`](scripts/flow-replay.sh) · [`marl_scores.py`](scripts/marl_scores.py) · [`vla_gradients.py`](scripts/vla_gradients.py) · [`check_changh95.py`](scripts/check_changh95.py) · [`verify_videos.py`](scripts/verify_videos.py) · [`tt_devices.py`](scripts/tt_devices.py) · [`policy_assets.py`](scripts/policy_assets.py) · [`restore_jepa_checkpoint.py`](scripts/restore_jepa_checkpoint.py) · [`setup-{flow,libero,policy,scores,tt}.sh`](scripts) · [`policy-requirements.txt`](scripts/policy-requirements.txt) |
| [`sources/`](sources) | 6파일 | [`repositories.tsv`](sources/repositories.tsv) · [`download-sources.csv`](sources/download-sources.csv) · [`file-hash-matches.csv`](sources/file-hash-matches.csv) · [`upstream-assets.tsv.gz`](sources/upstream-assets.tsv.gz) · [`backup-examples.tsv`](sources/backup-examples.tsv) · [`vla-upstream-checkouts.tsv`](sources/vla-upstream-checkouts.tsv) |
| [`tools/`](tools) | 11파일 | [`tools/public_results/`](tools/public_results/README.md) — HF 공개 수치 배열 선별·생성·복원([`read_result.py`](tools/public_results/read_result.py))·검증 스크립트 11개 |
| [`workspace/`](workspace) | 4폴더 (2,785파일) | [`workspace/scripts/`](workspace/scripts)(9: 컨테이너 스모크 테스트) · [`vla-jepa-rollout/`](workspace/vla-jepa-rollout)(8) · [`vla-jepa-training/`](workspace/vla-jepa-training)(37) · `workspace/workspace/`(2,731: [`tt_isaac/`](workspace/workspace/tt_isaac) 2,117파일, [`RDT2/`](workspace/workspace/RDT2/tenstorrent) 482파일, [`Decentralized-Pinch-Lift-Move/`](workspace/workspace/Decentralized-Pinch-Lift-Move/decplm_mujoco) 102파일, [`tt_smolvla/`](workspace/workspace/tt_smolvla) 20파일, [`ttest/rdt2-tenstorrent/`](workspace/workspace/ttest/rdt2-tenstorrent/README.md) 10파일) |
