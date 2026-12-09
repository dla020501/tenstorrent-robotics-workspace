# 서버 없이 실험 기록 복원하기

2026년 12월 9일 보존본입니다. [21종 포팅 색인](../README.md#모델별-포팅-코드)에는 논문별 코드와 측정 범위가 있습니다. 아래 자료는 연구 서버의 파일 경로나 실행 중인 웹사이트가 없어도 사용할 수 있습니다.

| 복원할 자료 | 보존 범위와 위치 |
|---|---|
| 포팅 코드와 연구 환경 | [공개 GitHub 스냅샷](https://github.com/dla020501/tenstorrent-robotics-workspace/tree/research-handoff-2026-12-09) · [당시 /opt 가상환경 8개의 패키지·Python 버전, 커널·드라이버와 실험 PCIe 정보](../reports/server-environment.json) · [원본 저장소·커밋](../sources/repositories.tsv) · [VLA 실험에 사용한 별도 체크아웃 22개와 수정 파일](../sources/vla-upstream-checkouts.tsv) |
| 측정 텐서와 학습 결과 | 기존 공개 결과 292개 파일, 104.41 GB. 수치 배열 26,927개와 학습 결과 20개를 포함합니다. 고정 리비전의 파일 크기·객체 해시를 다시 대조했습니다. [Hugging Face 보존본](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/tree/e88c6cf90c66f91b4a9001d3df1fe8015739bce0) |
| 웹에 게재한 실험 수치와 rollout | 측정 JSON 61개·CSV 2개, 학습 곡선 4개, MP4 경로 120개입니다. 같은 영상을 다른 결과 페이지에서 인용한 경우를 합치면 서로 다른 영상은 93개입니다. 웹 응답과 보관본을 파일별로 대조했습니다. [영상·측정 ZIP](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/resolve/c53086ffa0de43619e9139156b48d3258a710ba0/handoff/rollout-evidence.zip) · [해시 목록](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/blob/c53086ffa0de43619e9139156b48d3258a710ba0/handoff/SHA256SUMS) |
| VLA-JEPA 학습 체크포인트 10개 | CPU·NPU별 기본 실험, refinement, decoder, state, state-encoder 결과입니다. 원 배포 가중치에 적용할 변화량과 전처리 설정 변경분을 저장했습니다. [변형별 파일과 SHA-256](https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/blob/c53086ffa0de43619e9139156b48d3258a710ba0/handoff/vla-jepa/index.json) · [당시 학습 코드](../workspace/vla-jepa-training) |
| TT-Metal 작업 트리 수정 | OpenVLA의 RoPE·캐시 처리와 π₀의 544토큰 LIBERO 입력 메모리 배치를 수정한 2개 파일, RDT2 실험에서 TTML·Qwen을 수정한 13개 파일입니다. 두 패치를 각각 기준 커밋에 다시 적용해 15개 파일을 서버 원본과 바이트 단위로 대조했습니다. [OpenVLA·π₀ 패치](../patches/tt-metal-825e70b/openvla-pi0.patch) · [RDT2·TTML 패치](../patches/tt-metal-36dc937/local_changes.patch) · [업스트림 갱신 시 충돌한 6개 경로](../patches/tt-metal-36dc937/manifest.json) |

### 측정 파일과 영상 열기

아래 명령은 Linux에서 실험 사이트의 측정 자료를 내려받아 각 파일의 SHA-256을 확인합니다. `data/native/`에는 모델별 CPU·NPU 측정값이, `clips/`에는 학습 전후와 장치별 영상이 있습니다. [16편의 대표 영상과 실험 조건](../README.md#rollout-영상)

```bash
curl -fL -o rollout-evidence.zip https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/resolve/c53086ffa0de43619e9139156b48d3258a710ba0/handoff/rollout-evidence.zip
unzip -q rollout-evidence.zip -d rollout-evidence
(cd rollout-evidence && sha256sum --quiet -c SHA256SUMS)
```

### VLA-JEPA 학습 가중치 복원

예시는 상태 인코더를 NPU로 학습한 `state-encoder-npu`입니다. Linux에서 Git, curl, Hugging Face CLI(`hf`), Python 3.11 이상을 준비하세요. 원본 체크포인트와 복원본을 함께 둘 여유 공간 약 13 GB가 필요합니다. ZIP에는 원본과 달라진 블록의 XOR 값이 들어 있습니다. 스크립트가 원본 해시를 검사하고 모델·설정·전후처리 6개 파일을 복원해 각각 SHA-256을 확인합니다.

```bash
git clone --branch research-handoff-2026-12-09 https://github.com/dla020501/tenstorrent-robotics-workspace.git
cd tenstorrent-robotics-workspace
hf download lerobot/VLA-JEPA-Pretrain --revision e946c3e5b538d760f4b4ff239d1b1c12090c041d --local-dir jepa-base
curl -fL -o state-encoder-npu.zip https://huggingface.co/datasets/dla020501/tenstorrent-robotics-experiment-results/resolve/c53086ffa0de43619e9139156b48d3258a710ba0/handoff/vla-jepa/state-encoder-npu.zip
python3 scripts/restore_jepa_checkpoint.py jepa-base state-encoder-npu.zip restored-state-encoder-npu
```

변경분 ZIP 열 개(합계 12.08 MB)를 로그인 없이 다시 내려받아 10종을 모두 복원했습니다. 모델 파일 합계는 61.63 GB이고, 전후처리·설정까지 총 60개 파일의 SHA-256이 서버 원본과 일치했습니다. [검증 기록과 모델별 해시](../reports/server-handoff-verification.json)

학습의 개선 여부와 과제 성공률은 해당 rollout의 초기 상태와 실험 조건을 함께 확인하세요. [학습 전후 rollout 기록](../README.md#학습-후-rollout은-개선됐나) · [모델별 재현 명령](reproduce.md)

### 패치를 적용할 기준 커밋

| 패치 | Tenstorrent tt-metal 기준 커밋 |
|---|---|
| OpenVLA·π₀ | [825e70b4](https://github.com/tenstorrent/tt-metal/tree/825e70b4fd7dc51a622eba42ee2e119e7aca5dcf) |
| RDT2·TTML | [36dc9374](https://github.com/tenstorrent/tt-metal/tree/36dc937428db9506c924b6f3f6e490fdbc656377) |

깨끗한 기준 커밋 체크아웃에서 `git apply --check /path/to/file.patch`로 먼저 확인하고 `git apply /path/to/file.patch`로 적용할 수 있습니다. RDT2의 작업 기록에는 다음 업스트림 커밋으로 옮기는 과정에서 발생한 충돌도 남아 있습니다.

### 설치한 Tenstorrent 런타임 식별하기

| 서버에서 확인한 대상 | 버전과 확인 근거 |
|---|---|
| Forge 환경의 PJRT 플러그인 | 설치 패키지는 `pjrt-plugin-tt 1.4.0`입니다. 공식 [tt-xla 릴리스 태그 1.4.0의 커밋](https://github.com/tenstorrent/tt-xla/tree/941a6b866a9284cadd4b33e3c4b0dc973b3e8ba5)과 설치 파일의 지문을 함께 기록합니다. |
| Forge 환경의 PyTorch/XLA | `torch-xla 2.9.0+git56f8e61`. 설치본의 `torch_xla/version.py`가 기록한 XLA 커밋은 `56f8e61f32e1218b167ab08ab4015e2baaadf3b1`입니다. |
| Metal 환경의 TTNN | 설치 패키지는 `ttnn 0.79.0`입니다. [tt-metal 릴리스 태그 v0.79.0의 커밋](https://github.com/tenstorrent/tt-metal/tree/de546d3b146758714d900f11b218c8f9c805f410)과 위 표의 실험별 패치 기준 커밋은 서로 다른 기록입니다. |
| 서버 정리 시점의 tt-xla 소스 | 로컬 체크아웃은 [b09e8130](https://github.com/tenstorrent/tt-xla/tree/b09e8130c280a8f66aa4fe40fa0f6e734c2bbc72)입니다. 설치된 PJRT 플러그인의 정확한 빌드 커밋은 별도로 확인되지 않았습니다. |

다른 머신에서 Forge 환경을 맞출 때는 아래 SHA-256으로 설치 파일을 직접 대조할 수 있습니다. 세 파일 모두 서버에서 계산한 값이 설치 패키지의 `RECORD`와 일치했습니다. 파일 경로는 Python의 `site-packages` 기준입니다. [가상환경별 전체 패키지 목록](../reports/server-environment.json)

| PJRT 플러그인 설치 파일 | SHA-256 |
|---|---|
| `pjrt_plugin_tt/pjrt_plugin_tt.so` | `592ce4dd0232518fde86006d647c8b1c5ea2123add32c3eedab1d10d2d69189e` |
| `pjrt_plugin_tt/lib64/libTTMLIRCompiler.so` | `8bafb0f018bb33c79c0b92d691ffa33a9e64d344555d6f4c890fd1a599c4cb69` |
| `pjrt_plugin_tt/lib64/libtt_metal.so` | `7b7e42b9b33f320a4761db8546780b40a005ea63212ff9bd5711b4c8efc9b564` |

### 실험 중 남긴 원본 기록

- RDT2의 Qwen 14층에서 동일 입력의 CPU·NPU V 출력 최대 절대차는 0.37109375였습니다. 당시 작성한 한국어 문제 보고서와 옮긴 디렉터리에서 노트북을 실행한 검증 결과를 보관했습니다. [원본 보고서](../reports/rdt2-qwen-review/ISSUE_REPORT_ko.txt) · [노트북 검증 JSON](../reports/rdt2-qwen-review/PORTABLE_VALIDATION.json) · [경로 수정 diff](../reports/rdt2-qwen-review/PORTABILITY_CHANGES.patch)
- VLA-RFT는 11월 24일 원본 실행 명령과 첫 traceback도 남겼습니다. 이 실행은 데이터 로더에서 `dlimp`를 불러오지 못해 중단됐습니다. 다른 날 수행한 오프라인 GRPO 손실 실험은 별도 기록입니다. [당시 명령과 전체 로그](../reports/vla-rft-entry-20261124.txt) · [오프라인 학습 대조 코드](../experiments/port-nov30/threeway/rl/native_rl.py)

### 장비와 복원 검증 범위

보존 당시 호스트 커널은 Linux 5.15.0-187-generic, 컨테이너는 Ubuntu 24.04.5, Tenstorrent KMD는 2.10.0이었습니다. Forge 환경에서 확인한 버전은 CPU PyTorch 2.11.0, torch-xla 2.9.0+git56f8e61, PJRT-TT 1.4.0입니다. 실험별 Python 환경과 시뮬레이터가 다르므로 실행 시 해당 실험의 설치 스크립트를 사용하세요. [전체 환경 기록](../reports/server-environment.json) · [Blackhole 장치 확인과 설치](reproduce.md#blackhole에서-실행하기)

새로 복제한 공개 저장소에서 MAPush 종료 기록 300개를 재채점해 CPU 169개, NPU 159개 성공을 확인했습니다. 이 검사는 저장된 종료 상태에 성공 판정 코드를 다시 적용한 것입니다. 새 정책 학습이나 PhysX 재실행은 개별 실험 절차에 설명되어 있습니다. [판정 코드](../scripts/marl_scores.py) · [MAPush 실험 환경](../experiments/fp32-nov29/mid/README.md)
