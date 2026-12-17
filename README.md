# Tenstorrent Blackhole 로보틱스 · VLA · RL 포팅 및 실험 기록

**Tenstorrent Blackhole(Galaxy 32칩 · PCIe Gen5 ×8)**에서 로보틱스 정책 **21종**과 **RDT2-FM/VQ · VLA-JEPA · SmolVLA(4칩 400회) · 물리 시뮬레이터(`tt_isaac`) · TD-MPC2 월드 모델**을 실제로 포팅·학습·평가한 코드, SDK 패치, 실측 수치, 시뮬레이션 영상, 그리고 **Tenstorrent의 부족한 점과 해결·미해결 내역**을 공개합니다.

> [!IMPORTANT]
> **핵심 요약:**
> - **대표 결과:** PushT **199스텝 성공(CPU·NPU 동일)** · π₀ LIBERO **5경로 모두 성공** · VLA-Adapter **4/5 → 5/5** · MAPush 300환경 **CPU 169/300 vs NPU 159/300** · VLA-JEPA task 0 **4/4**(task 1 Goal CPU 성공/NPU 실패) · SmolVLA 4칩 400회 **0/400 (0%)**.
> - **잘 동작한 영역:** 큰 텐서의 BF16 연산(2,048토큰 SDPA ×8 왕복 `1.71 ms` vs 32T CPU `3.45 ms`, OpenVLA 32,064 전체 어휘 투영 ×8 왕복 `2.43 ms` vs 32T CPU `12.51 ms`)과 CPU 시뮬레이터 + 소형 정책을 직접 제어하는 RL(MAPush·decPLM).
> - **부족한 점:** ① 첫 학습 배치부터 LayerNorm/Conv 역전파 붕괴, ② 역전파·FP32·입력 길이 제약 누락, ③ 컴파일 실패 및 무음(silent) CPU 폴백, ④ `10⁻⁸` 수준의 합산 순서 차이가 닫힌 루프(closed-loop) 성공을 뒤집음, ⑤ 정밀도를 맞추려 재작성한 FP32 소형 정책·물리 엔진은 PCIe ×8에서도 CPU 대비 수십~백 배 이상 느림.

### 연결된 자료 · 대시보드

| 자료 | 내용 |
|---|---|
| **현재 저장소 (공개 GitHub)** | 21종 포팅 코드, 업스트림/TT-Metal 패치 18개, 원클릭 재현(`reproduce.sh`), MARL 영상 3편, 요약 리포트 |
| [**Hugging Face 데이터·모델 카드**](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results) | 공개 검증 파일 **292개(104.41 GB)** — 수치 배열 26,927개, 학습 변화량 20개, rollout 영상 13편, RDT2 110,882행 |
| [**VLA 포팅·학습 대시보드**](https://blackhole-vla-training.dla6415.chatgpt.site/) | [21종 3경로 매트릭스](https://blackhole-vla-training.dla6415.chatgpt.site/native-port#matrix) · [영상 모음(112클립)](https://blackhole-vla-training.dla6415.chatgpt.site/native-port#films) · [오프라인 ZIP(93고유영상)](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/resolve/c53086ffa0de43619e9139156b48d3258a710ba0/handoff/rollout-evidence.zip) |
| [**Research Atlas (장비 판정)**](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/research-verdict) | 1,288 에피소드·커널 실측·×8 지연시간 기반 연구 장비 평가 보고서 |
| [**복원 · 반납 문서**](docs/server-handoff.md) | [서버 없이 자료 복원하기](docs/server-handoff.md) · [전체 재현 안내](docs/reproduce.md) · [changh95 포트 비교](docs/changh95-ports.md) |

### 목차

1. [Tenstorrent(Blackhole)에서 부족한 점 · 한계 총정리](#1-tenstorrentblackhole에서-부족한-점--한계-총정리)
   - [연산 · 커널별 미지원 · 오류 · 무음 CPU 폴백 상세표](#연산--커널별-미지원--오류--무음-cpu-폴백-상세표)
2. [Rollout 영상 바로 보기 (CPU↔NPU 분기 11건 즉시 재생 · 인라인 MP4 16편 · 전 모델 473편)](#2-rollout-영상-16편-바로-보기)
   - [동일 환경·초기 상태 기준 CPU vs NPU 성패 분기 사례 (CPU 성공·NPU 실패 8건 · 역전 3건)](#대표-영상--동일-환경초기-상태-기준-cpu-vs-npu-성패-분기-사례)
   - [추가 인라인 MP4 영상 (클릭 재생 — 16편)](#추가-인라인-mp4-영상-클릭-재생--16편)
   - [22종 전 모델 Rollout 영상 즉시 보기](#22종-전-모델-rollout-영상-즉시-보기-총-473편-중-대표-링크)
3. [모델별 포팅 코드와 실측 결과 (21종)](#3-모델별-포팅-코드와-실측-결과-21종)
4. [포팅 중 수정한 코드와 업스트림 패치](#4-포팅-중-수정한-코드와-업스트림-패치)
5. [학습 후 rollout은 개선됐나](#5-학습-후-rollout은-개선됐나)
6. [21종 외 대규모 추가 실험 (RDT2 · VLA-JEPA · `tt_isaac` · `tt_smolvla` · TD-MPC2)](#6-21종-외-대규모-추가-실험-rdt2--vla-jepa--tt_isaac--tt_smolvla--td-mpc2)
7. [PCIe Gen5 ×8 지연시간 실측](#7-pcie-gen5-8-지연시간-실측)
8. [직접 재현하기 (`reproduce.sh`)](#8-직접-재현하기)
9. [`changh95` 공개 포트에서 가져와 사용한 코드 (4종)](#9-changh95-공개-포트에서-가져와-사용한-코드-4종)
10. [저장소 전체 디렉터리 및 핵심 파일 완전 안내](#10-저장소-전체-디렉터리-및-핵심-파일-완전-안내)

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

### 연산 · 커널별 미지원 · 오류 · 무음 CPU 폴백 상세표

`torch.nn` 52종 대조(`pytorch-cpu-npu-comparison`), 선형대수 22종([`kernel-survey/algebra`](experiments/fp32-nov29/kernel-survey/algebra/README.md)), 학습 커널 60케이스([`kernel-survey/training`](experiments/fp32-nov29/kernel-survey/training/README.md)), 영상 연산(`kernel-survey/vision`), ACT·TD-MPC2 커널 감사([`kernel-audit`](experiments/fp32-nov29/kernel-audit/conv/README.md))에서 확인한 개별 연산·커널 이슈입니다.

| 영역 | 연산 · 커널 | 증상 · 확인된 원인 (버전 포함) | 우회 또는 수정 여부 |
|---|---|---|---|
| **활성화 · 풀링 (`pytorch-xla` / `tt-mlir`)** | `nn.ELU` · `nn.CELU` backward | `elu_backward`가 `is_result=False` 플래그를 누락해 입력을 출력으로 오인 → `x=-3`에서 CPU `0.049787` vs NPU **`-2.0`** (`CELU` 1.5 순전파 IR `alpha` 해시 누락 포함) | 로컬 ATen C++ 확장 패치로 통과 |
| | `nn.SELU` backward | `xla_native_functions.yaml` `full_codegen`에만 등록되고 `autograd`에 누락 → **NPU 입력 기울기 `None`** | `AutogradXLA` 임시 등록 시 통과 |
| | `nn.AvgPool2d` backward · `PadOp` | TT-MLIR `StableHLOToTTIROpPadOpConversionPattern` 좌표 열거 순서가 행 우선 flatten과 어긋남 → 4×4 기울기 CPU `0.5` vs NPU **`0.75`** | 로컬 lowering 우회 검증 |
| **정규화 · 합성곱 · 선형** | `nn.LayerNorm` (ACT VAE) | `ttnn.batch_norm_training` lowering 시 배율·편향과 실행 통계 버퍼 공유 → 유한 입력 52,224개 전부가 비유한 출력, KL **`∞`** | FP32 쌍별 합산 LayerNorm으로 교체 |
| | `nn.GroupNorm` (`[1,512,16]`) | 순전파 MAE `0.000961`이나 **scale 기울기 MAE `0.13155`** (CPU 기울기 평균 `3.122`) | 미수정 |
| | `nn.Conv1d` · `nn.Conv2d` `dW` | TTNN reader index 버퍼 **132 B 요청 > 64 B 상한** 중단; 1×1 치환 후에도 L1(`1,395,968 B`) width-slicing 실패 | 1×1을 선형 투영+FP32 쌍별 합산으로 교체 |
| | `nn.Linear` FP32 (PJRT 1.4.0) | `default`·`hifi4` 모두 7케이스 중 1건만 통과, `linear_b32_52_128` 가중치 기울기 최대차 `0.03428` | 정밀도 필요 시 FP32 벡터 곱·쌍별 합산 |
| **Reduction · 미분 커널** | `sum` · `mean` (`reduce_op.cpp:136`) | `tt-metal` `use_sfpu_fp32_reduce`가 `AVG`·`MAX`만 포함하고 **`SUM`을 누락** → Adam 손실 최대 오차 `0.004702` | FP32 `slice_copy`·`add` 이진 합산 트리로 우회(`2.38×10⁻⁷`) |
| | `torch.cumsum` (TT-XLA FP32) | 4확률 끝값 CPU `1.0` vs NPU `0.99951171875` → 역CDF 4,096샘플 중 **3개 인덱스 범위 이탈** | 순차 덧셈 또는 TTNN 0.82 네이티브 누적합 |
| | `ttnn.prod_bw` · `ttnn.pow_bw` | TTNN 0.79.0에서 `prod_bw` 0 포함 행 무음 `0` 출력, `pow_bw`(`x²`) `x≤0`에서 `+∞` | **TTNN 0.82.0에서 1,024/1,024 수정 확인** |
| | `ttnn.gelu_bw` (`FastLut`) | TTNN 0.82.0 BF16 순전파는 되나 전용 backward 커널 부재로 `TT_FATAL` 중단 | `Accurate` / `Tanh` 변형 사용 |
| | `ttnn.moreh.norm_backward` (p=2) | TTNN 0.79/0.82 모두 **FP32 입력 거부** | BF16 입력 사용 |
| **임베딩 · 어텐션 · 마스크** | `ttnn.embedding_bw` | TTNN 0.79/0.82에서 **FP32 기울기 거부**, BF16에서도 **길이 16 거부** | BF16 길이 32 패딩 + 더미 기울기 0 |
| | 융합 SDPA (`ttnn` / `tt-train`) | Python TTNN은 **FP32 거부 및 backward 미노출**; C++ `tt-train` backward는 **`dropout=0`·동일 Q/K 길이** 필수 | 기본 TTNN matmul/softmax 조합으로 직접 구현 |
| | 불리언 마스크 / 스칼라 승격 | `bool` 텐서 `- 1` 중단(SmolVLA); Python 스칼라가 StableHLO **FP64 비교 6개** 생성(MAPush) | `int64` 캐스팅 / FP32 텐서 상수 사용 |
| **선형대수 · 제어 흐름 (PJRT 1.4.0)** | `svdvals` · JAX `while` 루프 | `stablehlo.while` 변환 미지원으로 컴파일 중단 (π₀·Octo 전체 그래프 포함) | 최종층/ScoreActor 분리 포팅 *(최신 `tt-mlir` 소스에 추가됐으나 미실측)* |
| | `cholesky` · `solve` · `eigvalsh` · `slogdet` | `cholesky`/`solve`/다변량 정규 `log_prob`는 `stablehlo.reduce` 실패; `eigvalsh`/`slogdet`는 Shardy 튜플 오류 | 6×6 고정 차원 수동 전개 (폴백 0) |
| | `cholesky_ex` · `solve_ex` · `qr` · `solve_triangular` | XLA 텐서를 반환하지만 실제로는 **호스트 CPU로 무음 폴백** | 6×6 삼각풀이 수동 전개(최대오차 `2.38×10⁻⁷`) |
| **영상 증강 · 리사이즈** | `grid_sampler_2d/3d` · `roi_align` · `interpolate(bilinear, aa=True)` | Torch-XLA에서 **순전파·역전파 모두 CPU 무음 폴백** (`interpolate` bilinear/nearest는 **역전파만 CPU 폴백**) | TTNN 직접 호출 검토 |
| | `ttnn.grid_sample` (TTNN 0.82) | **RGB 3채널 거부**(`TILE_WIDTH=32` 배수 필수), **`border`/`reflection` 패딩 거부**(`zeros`만 지원), **`nearest` 직접 호출 거부**(precomputed grid 필수), **5D 볼륨 거부**(4D만 지원) | 32채널 패딩 + `zeros` / precomputed grid로 부분 우회 |

---

## 2. Rollout 영상 16편 바로 보기

CPU와 NPU의 성패가 실제로 갈린 대표 분기 사례를 맨 앞에 배치했고, 아래에서 GitHub 인라인 16편과 22종 전 모델 473편의 영상을 모두 열람할 수 있습니다. GitHub 인라인 16편의 조건과 SHA-256은 [VLA·조작 정책 13편](reports/rollout-videos.csv) 및 [MAPush·decPLM 3편](reports/marl-videos.csv)에 있습니다.

### 대표 영상 · 동일 환경·초기 상태 기준 CPU vs NPU 성패 분기 사례

아래 사례는 모두 **동일한 시뮬레이터·태스크·초기 상태(초기 관측 SHA-256 일치)**와 **동일한 가중치(체크포인트)**에서 추론 장치(CPU vs NPU)만 바꿨을 때 성공·실패가 갈린 케이스입니다. 각 항목에 **순수 추론(fine-tuning 없음)**인지 **Fine-tuning / RL 학습 후 추론**인지 구분해 적었습니다.

#### 동일 환경·가중치 기준 CPU 성공 ↔ NPU 실패 (및 역전) 분기 사례 비교

| 구분 | 모델 | 실험 구분 (순수 추론 / Fine-tuning) | 동일 환경 · 초기 상태 | CPU 결과 | NPU 결과 | 원본 MP4 |
|---|---|---|---|---|---|---|
| CPU 성공 · NPU 실패 | **① OpenVLA 7B** | **순수 추론** (공개 Spatial 7B 가중치 · fine-tuning 없음) | LIBERO Spatial · seed 7 · 초기 0 *(관측 해시 일치)* | **성공** (77스텝) | **실패** (250스텝 · 전체 TTNN) | [CPU](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/openrl-openvla-hf.mp4) · [NPU](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/openrl-openvla-native.mp4) |
| CPU 성공 · NPU 실패 | **② VLA-JEPA** | **순수 추론** (공개 LIBERO 가중치 · fine-tuning 없음) | LIBERO Goal · task 1 · seed 7 · 초기 1 | **성공** (167스텝) | **실패** (300스텝) | [CPU](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/extra-jepa-cpu-libero_goal.mp4) · [NPU](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/extra-jepa-tt-libero_goal.mp4) |
| CPU 성공 · NPU 실패 | **③ ACT** | **Fine-tuning 후 추론** (출력층 7,182파라미터 CPU SGD 2회 · 동일 학습 가중치) | ALOHA Transfer Cube · seed 0 *(관측 해시 일치)* | **성공** (259스텝) | **실패** (300스텝) | [CPU](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/robot-act-cpu-cpu.mp4) · [NPU](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/robot-act-cpu-tt.mp4) |
| CPU 성공 · NPU 실패 | **④ Diffusion Policy** | **Fine-tuning 후 추론** (최종 1×1 Conv1d CPU SGD 2회 · 동일 학습 가중치, 기본 NPU 추론) | PushT · seed 42 *(관측 해시 일치)* | **성공** (199스텝) | **실패** (300스텝 · 최대 겹침 93.62%) | [CPU](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/robot-diffusion-cpu-cpu.mp4) · [NPU](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/robot-diffusion-cpu-tt.mp4) |
| CPU 성공 · NPU 실패 | **⑤ MergeVLA** | **Fine-tuning 후 추론** (TALL 병합 후 최종 투영층 NPU SGD 2회 · 동일 학습 가중치) | LIBERO Object · task 0 · seed 7 · 초기 0 *(관측 해시 일치)* | **성공** (211스텝) | **실패** (280스텝) | [CPU](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/libero-merge-3.mp4) · [NPU](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/libero-merge-1.mp4) |
| CPU 성공 · NPU 실패 | **⑥ VLA-Adapter** (96회 3경로) | **Fine-tuning 후 추론** (액션 헤드 96회 학습 · 동일 체크포인트, 최종 896→7층만 전환) | LIBERO Object · task 0 · 초기 0 *(관측 해시 일치)* | **성공** (128스텝) | 원본층 **성공**(156) / FP32 포트 **실패**(280) | [3경로 MP4](https://blackhole-vla-training.dla6415.chatgpt.site/clips/native/adapter-threeway.mp4) |
| CPU 성공 · NPU 실패 | **⑦ MAPush** (상위 정책) | **RL 학습 후 추론** (NPU RL 학습 완료 동일 체크포인트로 교차 추론) | Isaac Gym CPU PhysX · 상위 정책 · seed 2026 · 2번 환경 | **성공** (7,524스텝) | **실패** (8,002스텝 시간 초과) | [CPU](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/brief/media/mapush-cpu.mp4) · [NPU](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/brief/media/mapush-npu.mp4) |
| CPU 성공 · NPU 실패 | **⑧ decPLM** (2 kg 운반) | **RL 학습 후 추론** (CPU RL 학습 완료 동일 체크포인트로 교차 추론) | Isaac Gym CPU PhysX · 14초 운반 · seed 42102 *(관측 해시 일치)* | **성공** (들기·이동 유지, 9.00초) | **실패** (바닥 재접촉, 4.46초) | [CPU](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/brief/media/decplm-cpu.mp4) · [NPU](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/brief/media/decplm-npu.mp4) |
| **역전 (CPU 실패 · NPU 성공)** | **⑨ MAPush** (중간 정책) | **순수 추론** (저자 공개 가중치 · fine-tuning 없음) | Isaac Gym CPU PhysX · 저자 300환경 · seed 0 · env 2 | **실패** (1,002스텝) | **성공** (856스텝) | [CPU](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/marl-author-cpu-seed0-env2.mp4) · [NPU](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/marl-author-tt-seed0-env2.mp4) |
| **역전 (CPU 실패 · NPU 성공)** | **⑩ decPLM** (2 kg 운반) | **순수 추론** (저자 공개 가중치 · fine-tuning 없음) | Isaac Gym CPU PhysX · 14초 운반 · seed 42101 *(관측 해시 일치)* | **실패** (최장 들기 4.90초) | **성공** (최장 들기 9.00초) | [CPU](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/marl-decplm-pretrained-cpu-42101.mp4) · [NPU](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/marl-decplm-pretrained-tt-42101.mp4) |
| **역전 (CPU 실패 · NPU 성공)** | **⑪ VLA-Adapter** (2회 합산 순서) | **Fine-tuning 후 추론** (최종 출력층 CPU SGD 2회 · 동일 학습 가중치, 합산 순서만 차이) | LIBERO Object · task 0 · seed 7 · 초기 0 *(관측 해시 일치)* | **실패** (280스텝) | **성공** (131스텝 · CPU 쌍별합산도 131성공) | [CPU](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/brief/media/adapter-cpu.mp4) · [NPU](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/brief/media/adapter-npu.mp4) · [쌍별합산](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/brief/media/adapter-cpu-tree.mp4) |

> 아래에서 위 **11개 분기 사례 전부**를 **CPU 성공 · NPU 실패 (8건)**와 **역전 사례 · CPU 실패 · NPU 성공 (3건)**으로 나누어 GitHub 페이지 안에서 클릭 없이 바로 볼 수 있습니다. 원본 MP4 컨트롤러 재생은 각 항목의 MP4 링크 또는 [Hugging Face 데이터셋 카드](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results#rollout-영상-바로-보기)에서 열 수 있습니다. (Diffusion Policy는 최종 Conv1d를 별도 FP32 포트로 교체하면 아래 추가 MP4처럼 양쪽 199스텝 성공으로 회복됩니다.)

#### A. CPU 성공 · NPU 실패 사례 바로 보기 (8건)

**① OpenVLA 7B `[순수 추론 · 공개 Spatial 7B 가중치]`** — `LIBERO Spatial · seed 7 · 초기 0` *(관측 해시 일치)* · CPU **77스텝 성공** vs 전체 TTNN NPU **250스텝 실패** ([CPU MP4](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/openrl-openvla-hf.mp4) · [NPU MP4](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/openrl-openvla-native.mp4))

![OpenVLA 7B 순수 추론 CPU 77 성공 vs NPU 250 실패](media/divergent/01-openvla-7b-inference.webp)

**② VLA-JEPA `[순수 추론 · 공개 LIBERO 가중치]`** — `LIBERO Goal · task 1 · seed 7 · 초기 1` · CPU **167스텝 성공** vs NPU **300스텝 실패** ([CPU MP4](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/extra-jepa-cpu-libero_goal.mp4) · [NPU MP4](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/extra-jepa-tt-libero_goal.mp4))

![VLA-JEPA 순수 추론 CPU 167 성공 vs NPU 300 실패](media/divergent/02-vla-jepa-inference.webp)

**③ ACT `[Fine-tuning 후 추론 · 출력층 7,182파라미터 CPU SGD 2회 동일 가중치]`** — `ALOHA Transfer Cube · seed 0` *(관측 해시 일치)* · CPU **259스텝 성공** vs NPU **300스텝 실패** ([CPU MP4](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/robot-act-cpu-cpu.mp4) · [NPU MP4](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/robot-act-cpu-tt.mp4))

![ACT Fine-tuning 후 추론 CPU 259 성공 vs NPU 300 실패](media/divergent/05-act-seed0-finetuned.webp)

**④ Diffusion Policy `[Fine-tuning 후 추론 · 최종 1×1 Conv1d CPU SGD 2회 동일 가중치, 기본 NPU 추론]`** — `PushT · seed 42` *(관측 해시 일치)* · CPU **199스텝 성공** vs 기본 NPU **300스텝 실패 (최대 겹침 93.62%)** ([CPU MP4](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/robot-diffusion-cpu-cpu.mp4) · [NPU MP4](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/robot-diffusion-cpu-tt.mp4))

![Diffusion Policy Fine-tuning 후 추론 CPU 199 성공 vs 기본 NPU 300 실패](media/divergent/06-diffusion-pusht-finetuned.webp)

**⑤ MergeVLA `[Fine-tuning 후 추론 · TALL 병합 후 최종 투영층 NPU SGD 2회 동일 가중치]`** — `LIBERO Object · task 0 · seed 7 · 초기 0` *(관측 해시 일치)* · CPU **211스텝 성공** vs NPU **280스텝 실패** ([CPU MP4](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/libero-merge-3.mp4) · [NPU MP4](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/libero-merge-1.mp4))

![MergeVLA Fine-tuning 후 추론 CPU 211 성공 vs NPU 280 실패](media/divergent/07-mergevla-finetuned.webp)

**⑥ VLA-Adapter 96회 3경로 `[Fine-tuning 후 추론 · 액션 헤드 96회 학습 동일 체크포인트, 최종 896→7층만 전환]`** — `LIBERO Object · task 0 · 초기 0` *(관측 해시 일치)* · CPU **128성공** · 원본 NPU **156성공** vs FP32 포트 NPU **280실패** ([3경로 MP4](https://blackhole-vla-training.dla6415.chatgpt.site/clips/native/adapter-threeway.mp4))

![VLA-Adapter 96회 3경로 대조](media/divergent/08-vla-adapter-96step-3way.webp)

**⑦ MAPush 상위 정책 `[RL 학습 후 추론 · NPU RL 학습 완료 동일 체크포인트]`** — `Isaac Gym CPU PhysX · seed 2026 · 2번 환경` · CPU **7,524스텝 성공** vs NPU **8,002스텝 시간 초과** ([CPU MP4](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/brief/media/mapush-cpu.mp4) · [NPU MP4](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/brief/media/mapush-npu.mp4))

![MAPush 상위 정책 RL 학습 후 추론 CPU 7524 성공 vs NPU 8002 실패](media/divergent/10-mapush-upper-rl.webp)

**⑧ decPLM 2 kg 운반 `[RL 학습 후 추론 · CPU RL 학습 완료 동일 체크포인트]`** — `Isaac Gym CPU PhysX · 14초 운반 · seed 42102` *(관측 해시 일치)* · CPU **들기·이동 성공 (9.00초)** vs NPU **바닥 재접촉 실패 (4.46초)** ([CPU MP4](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/brief/media/decplm-cpu.mp4) · [NPU MP4](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/brief/media/decplm-npu.mp4))

![decPLM 42102 RL 학습 후 추론 CPU 9.00s 성공 vs NPU 4.46s 실패](media/divergent/11-decplm-42102-rl.webp)

#### B. 역전 사례 · CPU 실패 · NPU 성공 바로 보기 (3건)

**⑨ MAPush 중간 정책 `[순수 추론 · 저자 공개 가중치]`** — `Isaac Gym CPU PhysX · 저자 300환경 · seed 0 · env 2` · CPU **1,002스텝 실패** vs NPU **856스텝 성공** ([CPU MP4](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/marl-author-cpu-seed0-env2.mp4) · [NPU MP4](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/marl-author-tt-seed0-env2.mp4))

![MAPush 순수 추론 CPU 1002 실패 vs NPU 856 성공](media/divergent/03-mapush-mid-inference.webp)

**⑩ decPLM 2 kg 운반 `[순수 추론 · 저자 공개 가중치]`** — `Isaac Gym CPU PhysX · 14초 운반 · seed 42101` *(관측 해시 일치)* · CPU **실패 (최장 들기 4.90초)** vs NPU **성공 (최장 들기 9.00초)** ([CPU MP4](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/marl-decplm-pretrained-cpu-42101.mp4) · [NPU MP4](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/marl-decplm-pretrained-tt-42101.mp4))

![decPLM 순수 추론 CPU 4.90s 실패 vs NPU 9.00s 성공](media/divergent/04-decplm-42101-inference.webp)

**⑪ VLA-Adapter 2회 합산 순서 `[Fine-tuning 후 추론 · 최종 출력층 CPU SGD 2회 동일 가중치]`** — `LIBERO Object · task 0 · seed 7 · 초기 0` *(관측 해시 일치)* · CPU **280실패** vs NPU **131성공** · CPU 쌍별합산 **131성공** ([CPU MP4](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/brief/media/adapter-cpu.mp4) · [NPU MP4](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/brief/media/adapter-npu.mp4) · [CPU 쌍별합산 MP4](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/brief/media/adapter-cpu-tree.mp4))

![VLA-Adapter 2회 합산 순서 CPU 280 실패 vs NPU 131 성공 vs CPU 쌍별합산 131 성공](media/divergent/09-vla-adapter-2step-sumorder.webp)

### 추가 인라인 MP4 영상 (클릭 재생 — 16편)

<details>
<summary><strong>Diffusion Policy · PushT — 양쪽 모두 199스텝 성공 (1편)</strong></summary>

왼쪽 CPU 원본, 오른쪽 마지막 Conv1d FP32 NPU 포트. 시드 42에서 양쪽 모두 **199스텝 성공(보상 1.0)**. ([NPU 코드](experiments/port-nov30/device-only-kernels/diffusion_bridge/worker.py) · [재현 코드](scripts/pusht.py))

https://github.com/user-attachments/assets/44eb2a6b-96ea-4a2b-98ad-ed6666d6a40e

</details>

<details>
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

<details>
<summary><strong>MAPush · 다중 로봇 협동 밀기 — CPU RL 학습 체크포인트 시드 0 환경 2 (CPU 1,002실패 vs NPU 967성공 · 1편)</strong></summary>

CPU에서 FP32 RL 학습을 마친 **동일 체크포인트**와 동일 초기 상태(`Isaac Gym CPU PhysX · 저자 300환경 · seed 0 · env 2`)에서 위 CPU **1,002스텝 시간 초과**, 아래 Blackhole FP32 **967스텝 성공** *(전체 300개 초기 상태에서는 CPU 169/300, NPU 159/300)*. ([영상 생성 코드](experiments/fp32-nov29/mid/paired_video.py) · [원본 MP4](media/mapush-seed0-env2.mp4))

https://github.com/user-attachments/assets/73536af9-f933-4542-8aa7-bf1c46d99eb0

</details>

- **원본 다운로드 · 전체 473편 색인:** [**22종 전 모델 Rollout 영상 전체 카탈로그 (`docs/rollout-videos.md`)**](docs/rollout-videos.md) · [조작 정책 영상 13편(HF)](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/tree/main/rollouts) · [MAPush·decPLM 3편(`media/`)](media) · [웹 갤러리(112편)](https://blackhole-vla-training.dla6415.chatgpt.site/native-port#films)

> [!TIP]
> **🤗 Hugging Face에서 바로 볼 수 있는 영상·아카이브:**
> - [`rollouts/` 조작·VLA 영상 13편](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/tree/main/rollouts) — Hugging Face [데이터셋 카드](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results#rollout-영상-바로-보기)에서 **22종 전 모델 영상(55개 플레이어)을 인라인 `<video>`로 바로 재생**
> - [`reports/rollout-videos.csv`](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/blob/main/reports/rollout-videos.csv) — 영상별 모델·스텝·성공 여부·프레임·길이·SHA-256·평가 조건
> - [`handoff/rollout-evidence.zip`](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/resolve/c53086ffa0de43619e9139156b48d3258a710ba0/handoff/rollout-evidence.zip) — 웹 측정치 + 고유 영상 **93편(120경로)** 오프라인 일괄 다운로드

### 22종 전 모델 Rollout 영상 즉시 보기 (총 473편 중 대표 링크)

| 모델 | 바로 볼 수 있는 대표 Rollout 영상 (전부 라이브 MP4) | 전체 편수 |
|---|---|---:|
| **π₀** | 위 인라인 5편 · [TTNN 5/5 (ep0)](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/libero-pi0-native-tt-tt-0.mp4) · [CPU vs TT 학습](https://blackhole-vla-training.dla6415.chatgpt.site/clips/native/pi0-training.mp4) | 29편 |
| **OpenVLA 7B** | [전체 7B CPU 77성공](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/openrl-openvla-hf.mp4) vs [TTNN 250실패](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/openrl-openvla-native.mp4) · 96회([전](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-6-before.mp4)·[후](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-6-after.mp4)) · [4조합(TT→TT)](https://blackhole-vla-training.dla6415.chatgpt.site/clips/openrl/OpenVLA-tt-tt.mp4) | 12편 |
| **OpenVLA-OFT** | [학습 전](https://blackhole-vla-training.dla6415.chatgpt.site/clips/demo/oft_torch-base-cpu-init0-0.mp4) · [학습 후](https://blackhole-vla-training.dla6415.chatgpt.site/clips/demo/oft_torch-tt-cpu-init0-0.mp4) · [4조합(Atlas 0~3)](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/libero-oft-0.mp4) | 7편 |
| **HumanVLA** | PhysX 관절 추적([학습 전](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-7-before.mp4)·[학습 후](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-7-after.mp4)) · [CPU→CPU](https://blackhole-vla-training.dla6415.chatgpt.site/clips/regression/human-motion-cpu-cpu-frame10.mp4) · [TT→CPU](https://blackhole-vla-training.dla6415.chatgpt.site/clips/regression/human-motion-tt-cpu-frame10.mp4) | 5편 |
| **GR00T N1.5** | 보정층 2회([전](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-4-before.mp4)·[후](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-4-after.mp4)) · [4조합(Atlas 0~3)](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/libero-groot-0.mp4) · [CPU 6회(ep0)](https://blackhole-vla-training.dla6415.chatgpt.site/clips/expert/groot-roll-cpu-0.mp4) | 12편 |
| **VLA-Adapter** | [3경로 대조](https://blackhole-vla-training.dla6415.chatgpt.site/clips/native/adapter-threeway.mp4) · 합산 순서([CPU 280실패](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/brief/media/adapter-cpu.mp4)·[NPU 131성공](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/brief/media/adapter-npu.mp4)·[CPU쌍별합산 131성공](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/brief/media/adapter-cpu-tree.mp4)) · 256회([전](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-5-before.mp4)·[후](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-5-after.mp4)) | 36편 |
| **MergeVLA** | [학습 전](https://blackhole-vla-training.dla6415.chatgpt.site/clips/demo/merge_tall-base-cpu-init0-0.mp4) · [학습 후](https://blackhole-vla-training.dla6415.chatgpt.site/clips/demo/merge_tall-tt-cpu-init0-0.mp4) · [4조합(Atlas 0~3)](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/libero-merge-0.mp4) | 7편 |
| **Diffusion-VLA** | ALOHA 전이([초기 가중치](https://blackhole-vla-training.dla6415.chatgpt.site/clips/regression/divla-transfer-initial-cpu-seed0.mp4) · [NPU 학습 후](https://blackhole-vla-training.dla6415.chatgpt.site/clips/regression/divla-transfer-tt-cpu-seed0.mp4)) | 2편 |
| **DexVLA** | ALOHA 전이([초기 가중치](https://blackhole-vla-training.dla6415.chatgpt.site/clips/regression/dexvla-transfer-initial-cpu-seed0.mp4) · [NPU 학습 후](https://blackhole-vla-training.dla6415.chatgpt.site/clips/regression/dexvla-transfer-tt-cpu-seed0.mp4)) | 2편 |
| **EdgeVLA** | LIBERO 대체 디코더([초기](https://blackhole-vla-training.dla6415.chatgpt.site/clips/regression/edge-initial-cpu.mp4)·[NPU 학습 후](https://blackhole-vla-training.dla6415.chatgpt.site/clips/regression/edge-tt-cpu.mp4)) · [4조합(TT→TT)](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/openrl-edge-tt-tt.mp4) | 6편 |
| **SmolVLA** | [공식 추론 CPU](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/robot-smol-official-local-cpu.mp4) · [공식 추론 TTNN](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/robot-smol-official-local-tt.mp4) · [4조합(TT→TT)](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/robot-smol-tt-tt.mp4) · [베이스](https://blackhole-vla-training.dla6415.chatgpt.site/clips/expert/smol-base-0.mp4) | 7편 |
| **DreamVLA** | [CPU→CPU](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/libero-dream-cpu-cpu-0.mp4) · [CPU→TT](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/libero-dream-cpu-tt-0.mp4) · [TT→CPU](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/libero-dream-tt-cpu-0.mp4) · [TT→TT](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/libero-dream-tt-tt-0.mp4) | 4편 |
| **RL4VLA** | [CPU→CPU](https://blackhole-vla-training.dla6415.chatgpt.site/clips/openrl/RL4VLA-cpu-cpu.mp4) · [CPU→TT](https://blackhole-vla-training.dla6415.chatgpt.site/clips/openrl/RL4VLA-cpu-tt.mp4) · [TT→CPU](https://blackhole-vla-training.dla6415.chatgpt.site/clips/openrl/RL4VLA-tt-cpu.mp4) · [TT→TT](https://blackhole-vla-training.dla6415.chatgpt.site/clips/openrl/RL4VLA-tt-tt.mp4) | 8편 |
| **VLA-RFT** | [CPU→CPU](https://blackhole-vla-training.dla6415.chatgpt.site/clips/openrl/VLA-RFT-cpu-cpu.mp4) · [CPU→TT](https://blackhole-vla-training.dla6415.chatgpt.site/clips/openrl/VLA-RFT-cpu-tt.mp4) · [TT→CPU](https://blackhole-vla-training.dla6415.chatgpt.site/clips/openrl/VLA-RFT-tt-cpu.mp4) · [TT→TT](https://blackhole-vla-training.dla6415.chatgpt.site/clips/openrl/VLA-RFT-tt-tt.mp4) | 8편 |
| **RLinf-VLA** | [CPU→CPU](https://blackhole-vla-training.dla6415.chatgpt.site/clips/openrl/RLinf-VLA-cpu-cpu.mp4) · [CPU→TT](https://blackhole-vla-training.dla6415.chatgpt.site/clips/openrl/RLinf-VLA-cpu-tt.mp4) · [TT→CPU](https://blackhole-vla-training.dla6415.chatgpt.site/clips/openrl/RLinf-VLA-tt-cpu.mp4) · [TT→TT](https://blackhole-vla-training.dla6415.chatgpt.site/clips/openrl/RLinf-VLA-tt-tt.mp4) | 8편 |
| **ACT** | 위 인라인 3편 · ×8 전체 ACT([CPU→CPU](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/brief/media/act-full-cpu-cpu.mp4)·[TT→CPU](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/brief/media/act-full-tt-cpu.mp4)·[TT→TT](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/brief/media/act-full-tt-tt.mp4)) | 20편 |
| **Octo-Small** | 위 인라인 2편 · 2회 NPU([전](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-1-before.mp4)·[후](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-1-after.mp4)) · 128회 NPU([전](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-2-before.mp4)·[후](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-2-after.mp4)) · 128회 CPU([전](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-3-before.mp4)·[후](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-3-after.mp4)) | 31편 |
| **Diffusion Policy** | 위 인라인 1편(PushT 199성공) · [4조합(CPU→CPU](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/robot-diffusion-cpu-cpu.mp4) · [TT→TT)](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/robot-diffusion-tt-tt.mp4) | 6편 |
| **FlowPolicy** | 위 인라인 2편(Hammer 시드 42·43) · [4조합(TT→TT)](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/robot-flow-tt-tt.mp4) · [확장(TT→TT)](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/robot-flow-extended-tt-tt.mp4) | 12편 |
| **MAPush** | 위 인라인 1편(환경 2) · 상위 시드 2026([CPU 7,524성공](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/brief/media/mapush-cpu.mp4)·[NPU 8,002실패](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/brief/media/mapush-npu.mp4)) · [전체 227편](docs/rollout-videos.md#20-mapush-다중-로봇-협동-밀기-226편) | 227편 |
| **decPLM** | 위 인라인 2편(시드 42100) · 시드 42102([CPU 성공](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/brief/media/decplm-cpu.mp4)·[NPU 재접촉](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/brief/media/decplm-npu.mp4)) · [전체 22편](docs/rollout-videos.md#21-decplm-양팔-협동-운반-20편) | 22편 |
| **VLA-JEPA** | LIBERO Goal task 1([CPU 167스텝 성공](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/extra-jepa-cpu-libero_goal.mp4) vs [NPU 300스텝 실패](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/extra-jepa-tt-libero_goal.mp4)) | 2편 |

---

## 3. 모델별 포팅 코드와 실측 결과 (21종)

> [!TIP]
> **🤗 Hugging Face에서 바로 볼 수 있는 21종 결과·배열:**
> - **Dataset Viewer(브라우저 검색·필터):** [`policy_comparison` (21종 비교표)](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/viewer/policy_comparison/results) · [`measured_metrics` (원시 측정값 783행)](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/viewer/measured_metrics/results)
> - **원시 CSV:** [`reports/model-comparison.csv`](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/blob/main/reports/model-comparison.csv) · [`reports/model-metrics.csv`](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/blob/main/reports/model-metrics.csv)
> - **출력·기울기·행동 배열 26,927개:** [`index/tensor-fields.csv.gz`](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/blob/main/index/tensor-fields.csv.gz) · [`index/selection.csv`](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/blob/main/index/selection.csv) · [`numeric/` 245개 SafeTensors 묶음](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/tree/main/numeric) · [단일 배열 복원(`read_result.py`)](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results#수치-결과-하나-복원하기)
> - **학습 변화량 파일 20개 (총 1,405개 텐서):** [`updates/`](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/tree/main/updates) · [`updates/index.json`](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/blob/main/updates/index.json)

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
| **Octo-Small** · 보정층 128회 | CPU / NPU | CPU **2/3 → 0/3**<br>NPU **1/3 → 0/3** | 보류 시연 10개 중 9개 행동 오차 감소에도 rollout 성공 하락(2회 실험과 훈련 데이터·배치 상이). NPU([전](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-2-before.mp4)·[후](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-2-after.mp4)) · CPU([전](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-3-before.mp4)·[후](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-3-after.mp4)) |
| **GR00T N1.5** · LIBERO 보정층 2회 | CPU | **3/3 → 2/3** | 훈련 손실 `0.019144 → 0.012917` 감소. [전 영상](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-4-before.mp4) · [후 영상](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-4-after.mp4) |
| **OpenVLA 7B** · 행동 토큰 출력층 96회 | CPU | **1/1 → 1/1** | 같은 과제 `82 → 85스텝`. [전 영상](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-6-before.mp4) · [후 영상](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-6-after.mp4) · [기록](https://blackhole-vla-training.dla6415.chatgpt.site/data/openrl-summary.json) |
| **HumanVLA** · PhysX 관절 추적 | CPU PhysX | 관절 오차 **0.3015 → 0.2996 rad** | 평지 가구 없는 60스텝 추적(원래 HITR 가구 이동은 미측정). [전 영상](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-7-before.mp4) · [후 영상](https://blackhole-vla-training.dla6415.chatgpt.site/clips/pair-7-after.mp4) |

- **MAPush 중간 정책(학습 장치만 교체 · CPU 300환경 평가):** CPU 학습 **169/300**, NPU 학습 **163/300** (CPU학습만 성공 16, NPU학습만 성공 10). ([비교표](reports/model-comparison.csv))
- **🤗 Hugging Face에서 볼 수 있는 학습 전후 가중치 변화량 파일(20개 · 총 1,405개 텐서):** [`updates/`](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/tree/main/updates)에 π₀(4개), VLA-Adapter(3개), MergeVLA(3개), OpenVLA-OFT(3개), MAPush Adam(2개), RDT2-FM 50~250스텝(5개)의 학습 변화량(`.safetensors.zst`)과 기준 해시([`updates/index.json`](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/blob/main/updates/index.json))가 있습니다.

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
| **RDT2-FM / VQ + Qwen2.5-VL 검토** | • 자체 TTML/TTNN 구현 + 단독 TTNN(`ttest/rdt2-tenstorrent`, 스테레오 112²/384² MAE `0.00043`/`0.00045`, ALOHA 600스텝 NPU 관측 재계산 12,000개 통과, 양쪽 보상 0/4) + `changh95/rdt2-base-p150` 실측(위치 최대차 공개 worker `0.502 mm` vs 자체 TTML `5.526 mm`, 직접차 `5.300 mm`).<br>• Qwen2.5-VL 14층 검토: 상대 L2 Q `0.99%`, K `0.59%`, V `1.96%`(최대 절대차 `0.371`).<br>• **🤗 HF 제공:** 796개 보고서 **110,882행** + 50~250스텝 학습 변화량 **5개**. | [`workspace/workspace/RDT2/tenstorrent`](workspace/workspace/RDT2/tenstorrent) · [`workspace/workspace/ttest/rdt2-tenstorrent`](workspace/workspace/ttest/rdt2-tenstorrent/README.md) · [`reports/rdt2-qwen-review/ISSUE_REPORT_ko.txt`](reports/rdt2-qwen-review/ISSUE_REPORT_ko.txt) · [`reports/rdt2-measurements.csv.gz`](reports/rdt2-measurements.csv.gz) · [HF 110,882행](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/blob/main/reports/rdt2-measurements.csv.gz) · [HF 학습 변화량 5개](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/tree/main/updates) |
| **VLA-JEPA (Galaxy 패치 & 학습)** | • Galaxy 코어 격자 폭 ≤12 패치 적용 후 LIBERO 4개 suite task 0에서 CPU·NPU 모두 **4/4**, task 1에서 NPU **3/4**(Goal 에피소드 CPU `167스텝` 성공 vs NPU `300스텝` 실패 — [CPU 영상](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/extra-jepa-cpu-libero_goal.mp4) · [NPU 영상](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/extra-jepa-tt-libero_goal.mp4)).<br>• **🤗 HF 제공:** 고정 리비전 `handoff/`에 학습 체크포인트 변경분 10종 보관. | [`workspace/vla-jepa-rollout`](workspace/vla-jepa-rollout) · [`workspace/vla-jepa-training`](workspace/vla-jepa-training) · [`reports/changh95-comparison.json`](reports/changh95-comparison.json) · [HF `handoff/`](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/tree/c53086ffa0de43619e9139156b48d3258a710ba0/handoff) |
| **`tt_isaac` (Blackhole 물리 엔진 포트)** | • **2,117개 파일** 규모의 MuJoCo/Isaac 물리 시뮬레이터 포팅(Broadphase, Native CCD, TGS, Newton, FP64 Double-Double Cholesky/SFPU, L1 상주 그룹 분해).<br>• 160개 SPD 시스템과 64×16 궤적에서 정확도 통과했으나 NPU **`67.2–71.8 env-step/s`** vs CPU **`10,129–11,919 env-step/s`** (비율 `0.0056–0.0071×`). | [`workspace/workspace/tt_isaac`](workspace/workspace/tt_isaac) |
| **`tt_smolvla` (4칩 물리제약 LIBERO 사후학습)** | • `lerobot/smolvla_base` VLM 동결 + 4칩 1×4 메시 하이브리드 TT-NN/CPU로 MuJoCo 10스텝 궤적 제약(관절·EEF VJP) 포함 **1,000스텝** 사후학습.<br>• **400회 실제 폐루프 평가**(Spatial·Object·Goal·Long 각 100회): 총 **0/400 (0%)** 성공, 총 평가 7시간 27분 18초(배치 20개 행동 청크 1회 예측 평균 `38.742초`, p95 `40.997초`, 10스텝마다 재계획). | [`workspace/workspace/tt_smolvla`](workspace/workspace/tt_smolvla) |
| **TD-MPC2 월드 모델 & 커널 조사** | • HumanoidBench TD-MPC2(9,056 params) 3스텝 언롤에서 첫 Adam 전 기울기 5,494개 비유한, LayerNorm 3곳 교체 후 4회차 폭주.<br>• 선형대수 22종(`cholesky`/`svdvals`/`cumsum`) 및 TTNN 0.79 vs 0.82 학습 커널(`embedding_bw`, `gelu_bw`, `prod_bw`, `pow_bw`, SDPA) 실측. | [`experiments/fp32-nov29/kernel-audit/world/README.md`](experiments/fp32-nov29/kernel-audit/world/README.md) · [`experiments/fp32-nov29/kernel-survey/algebra/README.md`](experiments/fp32-nov29/kernel-survey/algebra/README.md) · [`experiments/fp32-nov29/kernel-survey/training/README.md`](experiments/fp32-nov29/kernel-survey/training/README.md) |
| **MAPush Adam 위치 고정 대조** | • 동일 고정 기울기 10에포크 CPU vs XLA Adam 240행 대조(1에포크 policy 최대차 `2.98×10⁻⁸`).<br>• **🤗 HF 제공:** 에포크별 240행 CSV + CPU/XLA 변화량 파일 2개(각 60텐서). | [`experiments/marl-nov27/adam_control/fixed_adam.py`](experiments/marl-nov27/adam_control/fixed_adam.py) · [`reports/mapush-adam-epochs.csv`](reports/mapush-adam-epochs.csv) · [HF 240행 CSV](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/blob/main/reports/mapush-adam-epochs.csv) · [HF Adam 변화량](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/tree/main/updates) |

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
- **🤗 Hugging Face에서 볼 수 있는 지연시간 자료:** [`reports/mapush-pcie-x8-latency.csv`](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/blob/main/reports/mapush-pcie-x8-latency.csv)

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

## 9. `changh95` 공개 포트에서 가져와 사용한 코드 (4종)

[`changh95` 공개 모델](https://huggingface.co/changh95)에서 실제로 코드를 가져와 실행·대조한 4종만 정리했습니다.

| 모델 | `changh95`에서 가져온 코드 | 실측·대조 결과 |
|---|---|---|
| **GR00T N1.5** | [`changh95/GR00T-N1.5-3B-p150`](https://huggingface.co/changh95/GR00T-N1.5-3B-p150/tree/a6a958d29f2a00ac3d608a667bd8f1d31cb49e15)의 CPU FP32 참조 구현 실행 *(21종 표의 LIBERO 보정층은 별도 실험)* | 공개 CPU 구현 vs NVIDIA FP32 기준 최대차 **0.00000119 rad** (50프레임 MSE `0.040352 rad²`, 로컬 NPU 전체 실행 0회) |
| **π₀.₅** | [`changh95/pi05-base-bh-galaxy`](https://huggingface.co/changh95/pi05-base-bh-galaxy/tree/92e1864fc0f369124a90017c972f3bf053fc1d63) · [`changh95/pi05-base-p150`](https://huggingface.co/changh95/pi05-base-p150/tree/e2326a459d60574b739a853da6bda15e5049777a) CPU 참조 구현 및 배포자 NPU 출력 대조 *(위 π₀ 영상 5편은 원본 openpi JAX)* | 동일 관측 24개 CPU 출력 vs 배포자 단일 칩 NPU 평균 상관계수 **0.999862** (8칩 **0.999963**) |
| **RDT2-FM** | [`changh95/rdt2-base-p150`](https://huggingface.co/changh95/rdt2-base-p150/tree/93e0e03be45ac35e4f6967b6d4ef8dee08db2981)의 최적화 worker·TTNN 추론 실측 및 학습 앞단 재사용 | TwoArmLift 0/3; UR5e 예측 위치 최대차 공개 worker `0.502 mm` vs 자체 TTML `5.526 mm`(직접차 **5.300 mm**). [HF 기록](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/blob/main/reports/rdt2-measurements.csv.gz) |
| **VLA-JEPA** | [`changh95/vla-jepa-base-p150`](https://huggingface.co/changh95/vla-jepa-base-p150/tree/43fb87df5edfe1e1362238733760f28fea25a763)의 CPU 참조 및 NPU megakernel에 Galaxy 코어 격자 폭 ≤12 패치 적용 | LIBERO 4개 suite task 0 CPU·NPU **4/4**; task 1 NPU **3/4** (Goal **CPU 167성공 vs NPU 300실패** — [CPU 영상](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/extra-jepa-cpu-libero_goal.mp4) · [NPU 영상](https://blackhole-vla-research-atlas.dla6415.chatgpt.site/media/extra-jepa-tt-libero_goal.mp4)) |

- [4종 상세 기록](docs/changh95-ports.md) · [비교값·소스 해시](reports/changh95-comparison.json) · [재검산 스크립트](scripts/check_changh95.py)

---

## 10. 저장소 전체 디렉터리 및 핵심 파일 완전 안내

이 공개 저장소 최상위의 모든 디렉터리(9개)와 핵심 파일을 누락 없이 정리했습니다.

| 최상위 디렉터리 | 규모 | 수록된 모든 구성 요소와 역할 |
|---|---:|---|
| [`docs/`](docs) | 4파일 | [`reproduce.md`](docs/reproduce.md)(CPU·Blackhole 재현 가이드) · [`rollout-videos.md`](docs/rollout-videos.md)(**22종 전 모델 rollout 영상 473편 전체 카탈로그**) · [`changh95-ports.md`](docs/changh95-ports.md)(`changh95`에서 가져온 4종 대조) · [`server-handoff.md`](docs/server-handoff.md)(서버 없이 전체 복원 안내) |
| [`experiments/`](experiments) | 9폴더 (1,285파일) | [`fp32-nov29/`](experiments/fp32-nov29)(508: `mid`, `upper`, `decplm`, `policies-b/c`, `tasks`, `kernel-audit`, `kernel-survey`, `latency-x8`) · [`port-nov30/`](experiments/port-nov30)(280: `threeway`, `device-only-kernels`, `demo`, `expert`, `openrl`, `regression`) · [`marl-nov25/`](experiments/marl-nov25)(140) · [`vla7/`](experiments/vla7)(105) · [`rdt2-assets/`](experiments/rdt2-assets)(94) · [`marl-nov27/`](experiments/marl-nov27)(88: `adam_control/fixed_adam.py`) · [`vla-web-replays/`](experiments/vla-web-replays)(63) · [`rdt-paper-cpu/`](experiments/rdt-paper-cpu)(4) · [`ttest-fresh/`](experiments/ttest-fresh)(3) |
| [`media/`](media) | 14파일 | 원본 MP4 3편([`mapush-seed0-env2.mp4`](media/mapush-seed0-env2.mp4) · [`decplm-cpu--cpu-42100.mp4`](media/decplm-cpu--cpu-42100.mp4) · [`decplm-tt-xla--tt-xla-42100.mp4`](media/decplm-tt-xla--tt-xla-42100.mp4)) + [`divergent/`](media/divergent)(CPU↔NPU 성패 분기 좌·우 병렬 애니메이션 WebP 11편) |
| [`patches/`](patches) | 18파일 | [`tt-metal-36dc937/`](patches/tt-metal-36dc937/local_changes.patch)(2) · [`tt-metal-825e70b/openvla-pi0.patch`](patches/tt-metal-825e70b/openvla-pi0.patch) · [`workspace/state/rdt2/metal-runtime-36dc937/`](patches/workspace/state/rdt2/metal-runtime-36dc937)(Qwen2.5-VL·TTML 13개 패치) · [decPLM rewards 패치](patches/workspace/workspace/Decentralized-Pinch-Lift-Move/drail_extensions/drail_extensions/research_bikram/mdp/rewards.py.patch) · [RDT2 train.py 패치](patches/workspace/workspace/RDT2/train.py.patch) |
| [`reports/`](reports) | 25파일 | 핵심 비교·수치([`model-comparison.csv`](reports/model-comparison.csv), [`model-metrics.csv`](reports/model-metrics.csv), [`rdt2-measurements.csv.gz`](reports/rdt2-measurements.csv.gz), [`mapush-pcie-x8-latency.csv`](reports/mapush-pcie-x8-latency.csv), [`mapush-adam-epochs.csv`](reports/mapush-adam-epochs.csv)), 영상 메타([`rollout-videos.csv`](reports/rollout-videos.csv), [`marl-videos.csv`](reports/marl-videos.csv)), 재현/행동 아카이브([`reproduction-checks.json`](reports/reproduction-checks.json), [`act-actions.json.gz`](reports/act-actions.json.gz), [`act-aloha-seed42.json`](reports/act-aloha-seed42.json), [`pusht-seed42.json`](reports/pusht-seed42.json), [`libero-actions.json.gz`](reports/libero-actions.json.gz), [`flow-hammer.json.gz`](reports/flow-hammer.json.gz), [`mapush-terminal-records.json.gz`](reports/mapush-terminal-records.json.gz), [`decplm-physx-measurements.json.gz`](reports/decplm-physx-measurements.json.gz), [`vla-layer-observations.npz`](reports/vla-layer-observations.npz), [`vla-layer-references.json`](reports/vla-layer-references.json), [`vla-rft-entry-20261124.txt`](reports/vla-rft-entry-20261124.txt)), changh95/환경([`changh95-comparison.json`](reports/changh95-comparison.json), [`changh95-local-actions.npz`](reports/changh95-local-actions.npz), [`server-environment.json`](reports/server-environment.json), [`server-handoff-verification.json`](reports/server-handoff-verification.json)), RDT2 검토([`rdt2-qwen-review/`](reports/rdt2-qwen-review/ISSUE_REPORT_ko.txt) 3파일) |
| [`scripts/`](scripts) | 19파일 | [`reproduce.sh`](scripts/reproduce.sh) · [`pusht.py`](scripts/pusht.py) · [`act_aloha.py`](scripts/act_aloha.py) · [`libero_replay.py`](scripts/libero_replay.py) · [`flow_replay.py`](scripts/flow_replay.py) · [`flow-replay.sh`](scripts/flow-replay.sh) · [`marl_scores.py`](scripts/marl_scores.py) · [`vla_gradients.py`](scripts/vla_gradients.py) · [`check_changh95.py`](scripts/check_changh95.py) · [`verify_videos.py`](scripts/verify_videos.py) · [`tt_devices.py`](scripts/tt_devices.py) · [`policy_assets.py`](scripts/policy_assets.py) · [`restore_jepa_checkpoint.py`](scripts/restore_jepa_checkpoint.py) · [`setup-{flow,libero,policy,scores,tt}.sh`](scripts) · [`policy-requirements.txt`](scripts/policy-requirements.txt) |
| [`sources/`](sources) | 6파일 | [`repositories.tsv`](sources/repositories.tsv) · [`download-sources.csv`](sources/download-sources.csv) · [`file-hash-matches.csv`](sources/file-hash-matches.csv) · [`upstream-assets.tsv.gz`](sources/upstream-assets.tsv.gz) · [`backup-examples.tsv`](sources/backup-examples.tsv) · [`vla-upstream-checkouts.tsv`](sources/vla-upstream-checkouts.tsv) |
| [`tools/`](tools) | 11파일 | [`tools/public_results/`](tools/public_results/README.md) — HF 공개 수치 배열 선별·생성·복원([`read_result.py`](tools/public_results/read_result.py))·검증 스크립트 11개 |
| [`workspace/`](workspace) | 4폴더 (2,785파일) | [`workspace/scripts/`](workspace/scripts)(9: 컨테이너 스모크 테스트) · [`vla-jepa-rollout/`](workspace/vla-jepa-rollout)(8) · [`vla-jepa-training/`](workspace/vla-jepa-training)(37) · `workspace/workspace/`(2,731: [`tt_isaac/`](workspace/workspace/tt_isaac) 2,117파일, [`RDT2/`](workspace/workspace/RDT2/tenstorrent) 482파일, [`Decentralized-Pinch-Lift-Move/`](workspace/workspace/Decentralized-Pinch-Lift-Move/decplm_mujoco) 102파일, [`tt_smolvla/`](workspace/workspace/tt_smolvla) 20파일, [`ttest/rdt2-tenstorrent/`](workspace/workspace/ttest/rdt2-tenstorrent/README.md) 10파일) |

- **🤗 Hugging Face에서 볼 수 있는 전체 외부 출처·293파일 색인·단일 배열 복원 자료:** [외부 가중치·데이터 받기 안내](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results#외부-가중치와-데이터-받기) · [외부 출처 81개(`sources/download-sources.csv`)](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/blob/main/sources/download-sources.csv) · [SHA-256 대조 127개(`sources/file-hash-matches.csv`)](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/blob/main/sources/file-hash-matches.csv) · [전체 293파일 색인](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results#데이터셋-전체-293개-파일-색인) · [단일 배열 즉시 복원(`read_result.py`)](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results#수치-결과-하나-복원하기) · [`SHA256SUMS`](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/blob/main/SHA256SUMS) · [`.gitattributes`](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/blob/main/.gitattributes)
