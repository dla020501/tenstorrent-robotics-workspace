# 실험 재현

모든 명령은 공개 저장소 루트에서 실행합니다. 데이터와 가중치는 고정한 배포처 리비전에서 받습니다. 시뮬레이션과 기울기 검증은 새 디렉터리에 결과를 저장합니다. `--out`을 생략하면 이름이 겹치지 않는 디렉터리를 만듭니다.

## 준비

검증 환경은 Linux x86-64입니다. 영상 검사에는 Python 3.10 이상과 FFmpeg의 `ffprobe`가 필요합니다. PushT·ACT·VLA 기울기 계산은 Python 3.12, LIBERO·FlowPolicy는 Python 3.10을 사용합니다. 런처가 실험별 가상환경을 만들어 패키지를 설치합니다. `python3.10`이나 `python3.12` 실행 파일을 찾을 수 없으면 설치된 `uv`에서도 해당 버전을 찾습니다.

```bash
git clone https://github.com/dla020501/tenstorrent-robotics-workspace.git
cd tenstorrent-robotics-workspace
./scripts/reproduce.sh --help
```

Ubuntu에서 필요한 시스템 도구는 다음 명령으로 준비할 수 있습니다. Python을 `uv`로 관리한다면 `uv python install 3.10 3.12`를 한 번 실행하세요. [uv의 Python 설치 안내](https://docs.astral.sh/uv/guides/install-python/)

```bash
sudo apt-get install git curl ffmpeg libegl1 libgl1-mesa-dri
```

### 영상 원본 검증

```bash
./scripts/reproduce.sh videos --out reproduced/videos
```

Hugging Face 고정 리비전에서 가져온 13편과 이 저장소의 MAPush·decPLM 3편 모두 SHA-256, H.264 코덱, 프레임 수, 길이를 대조합니다. 이미 있는 파일도 다시 확인합니다. 마지막 줄의 `16/16`이 판정 기준입니다. [VLA·조작 영상별 기준값](../reports/rollout-videos.csv) · [MAPush·decPLM 영상별 기준값](../reports/marl-videos.csv)

## 새로 학습하고 정책으로 rollout하기

### Diffusion Policy · PushT

```bash
./scripts/reproduce.sh pusht-cpu --strict --out reproduced/pusht-cpu
```

배포 정책과 PushT 시연 0번의 이미지·상태·행동을 내려받습니다. 체크포인트는 약 1.05 GB입니다. 나머지 가중치를 동결하고 마지막 Conv1d를 CPU에서 두 번 SGD로 갱신합니다. 학습률은 `1e-4`, 시뮬레이터 시드는 42, 정책 시드는 31입니다. 이후 정책이 새 관측을 보고 행동을 계산합니다.

기준 손실은 `0.0014821244`, `0.0025449239`입니다. 기준 rollout은 **199스텝 성공, 최고 보상 1.0**입니다. `result.json`에서 학습한 층, 초기 관측, 전체 행동열의 SHA-256 일치 여부를 각각 확인할 수 있습니다. `rollout.mp4`는 이번 실행에서 생긴 영상입니다. [학습·평가 코드](../scripts/pusht.py) · [CPU·NPU 기준 행동열](../reports/pusht-seed42.json)

### ACT · ALOHA Transfer Cube

```bash
./scripts/reproduce.sh act-release --strict --out reproduced/act-release
```

배포 체크포인트를 내려받아 원본 LeRobot ACT 정책을 CPU에서 실행합니다. 매 100스텝마다 새 관측을 받아 다음 100개 행동을 생성합니다. 시드 42의 기준값은 정책 호출 3회, **300스텝, 최고 보상 2.0, 큐브 전달 실패**입니다. `--strict`는 성공 여부·스텝·보상에 더해 초기 관측과 행동열의 해시까지 검사합니다. [공급자 가중치](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human/tree/ba73b2766f1371cdc133ca4efb97eb090d744625) · [ACT 기준값](../reports/act-aloha-seed42.json)

## Blackhole에서 실행하기

아래 장치 검증은 Linux Tenstorrent 드라이버가 설치된 Blackhole과 PCIe 5.0 x8 링크를 사용합니다. 사용자 공간의 별도 Python 3.12 환경에는 실험 버전인 `pjrt-plugin-tt 1.4.0`과 `torch-xla 2.9.0+git56f8e61`을 설치합니다. `TT_WORKER_PYTHON`은 이 환경의 실행 파일입니다. [Tenstorrent 설치 안내](https://docs.tenstorrent.com/tt-xla/) · [설치 스크립트](../scripts/setup-tt.sh)

```bash
python3 scripts/tt_devices.py
bash scripts/setup-tt.sh
export TT_WORKER_PYTHON="$PWD/.venv-tt/bin/python"

# 연구 서버에서 확인한 값. 자기 장치의 런타임 selector와 Linux minor를 넣으세요.
SELECTOR=13
NODE=13
"$TT_WORKER_PYTHON" scripts/tt_devices.py --selector "$SELECTOR" --node "$NODE"
./scripts/reproduce.sh pusht-port --selector "$SELECTOR" --node "$NODE" --strict --out reproduced/pusht-port
```

`NODE`는 `/dev/tenstorrent/<번호>`입니다. `SELECTOR`는 TT 런타임 장치 선택 번호이며 호스트에 따라 두 번호가 다를 수 있습니다. probe가 실제 연산 후 열린 장치 파일, PCI 주소, 장치와 상위 포트 양쪽의 협상 폭·속도를 출력합니다.

PushT의 `port`도 같은 CPU 학습으로 출발합니다. rollout 중 마지막 Conv1d의 행렬곱을 FP32로 NPU에 보내고, 나머지 정책과 물리 시뮬레이션은 CPU에서 실행합니다. 기준은 CPU와 동일한 학습층 해시, **NPU forward 2,500회**, CPU fallback 0건, **199스텝 성공**입니다. CPU와 포팅 실행 각각의 행동열은 각자의 기준 해시와 대조합니다. [원래 FP32 장치 연산](../experiments/fp32-nov29/tasks/worker.py)

## VLA 7종의 층 기울기 대조

HumanVLA, DexVLA, Diffusion-VLA, DreamVLA, EdgeVLA, SmolVLA, GR00T에서 기록한 층 입력 `X`와 그 출력에 대한 손실 미분 `dY`로 가중치 기울기 `dYᵀX`를 다시 계산합니다. CPU 계산의 SHA-256을 보관한 기울기와 대조하고, NPU 경로는 CPU 대비 최대 절대 오차와 fallback을 기록합니다. 각 모델이 사용한 층과 입력의 유래는 [모델별 기록](../reports/vla-layer-references.json)에 있습니다.

```bash
./scripts/reproduce.sh gradients-cpu --out reproduced/vla-cpu
./scripts/reproduce.sh gradients-native --strict --selector "$SELECTOR" --node "$NODE" --out reproduced/vla-native
./scripts/reproduce.sh gradients-port --strict --selector "$SELECTOR" --node "$NODE" --out reproduced/vla-port

# 하나만 실행하려면
./scripts/reproduce.sh gradients-cpu --model dexvla --out reproduced/dexvla-cpu
```

`native`는 저자 층 형태로 PyTorch/XLA autograd를 실행하고, `port`는 곱셈과 이진 합산으로 포팅한 장치 연산을 실행합니다. 같은 `dY`를 공급하므로 이 기울기는 층의 초기 가중치 값에 의존하지 않습니다. 이 검증에서는 전체 정책의 손실, 전체 가중치 학습, 태스크 성공률을 다시 계산하지 않습니다. [실행 코드](../scripts/vla_gradients.py)

## 기록된 행동으로 물리 시뮬레이션 다시 돌리기

아래 명령은 모두 일반 CPU에서 실행합니다. `native`, `port`, `tt`가 붙은 이름은 행동 기록이나 가중치의 출처를 뜻합니다. 당시의 행동을 새 시뮬레이터에 순서대로 넣어 종료 조건과 결과를 비교합니다. 정책 추론·학습을 새로 수행하는 명령은 위에 별도로 적었습니다.

| 실험 | 실행할 케이스 이름 | 원래 결과 |
|---|---|---|
| π₀ · LIBERO Object | `pi0-cpu`, `pi0-native`, `pi0-port`, `pi0-cpu-after-native`, `pi0-cpu-after-port` | 같은 초기 상태에서 순서대로 166, 138, 166, 156, 166스텝 성공 |
| Octo · LIBERO Object | `octo-cpu`, `octo-port` | 두 경로 모두 280스텝 제한 도달 |
| ACT · ALOHA Transfer | `act-replay-release`, `act-replay-cpu`, `act-replay-tt` | 세 가중치에 대한 원본 CPU 평가 행동열. 모두 300스텝 실패, 최고 보상 2.0 |
| FlowPolicy · Adroit Hammer | `flow-42-cpu`, `flow-42-port`, `flow-43-cpu`, `flow-43-port` | 시드별로 CPU·포팅 양쪽 모두 200스텝 실패. 매 스텝 보상과 저장한 관절 위치도 대조 |
| Diffusion Policy · PushT | `pusht-replay-cpu`, `pusht-replay-port` | 두 행동열 모두 199스텝 성공, 최고 보상 1.0 |

```bash
./scripts/reproduce.sh pi0-cpu --out reproduced/pi0-cpu
./scripts/reproduce.sh octo-port --out reproduced/octo-port
./scripts/reproduce.sh act-replay-tt --strict --out reproduced/act-replay-tt
./scripts/reproduce.sh pusht-replay-port --strict --out reproduced/pusht-replay-port
```

LIBERO는 저자 저장소의 고정 커밋에서 시뮬레이터와 자산을 받고 `libero_object`의 task 0, 초기 상태 0, 시드 7을 사용합니다. [LIBERO 고정 리비전](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01)

FlowPolicy는 저자가 사용한 MuJoCo 2.1.0과 `mujoco-py`를 사용합니다. Ubuntu 24.04의 다음 패키지는 첫 실행에서 C 확장을 빌드하는 데 필요합니다. 사설 드라이버나 NPU 없이 실행할 수 있습니다. [FlowPolicy 고정 리비전](https://github.com/zql-kk/FlowPolicy/tree/86d10c14972b4eab083abec9026749c340f8e5ed)

```bash
sudo apt-get install build-essential gcc-13 libosmesa6-dev libglew-dev libgl1-mesa-dev patchelf
./scripts/reproduce.sh flow-42-port --out reproduced/flow-42-port
```

## MAPush·decPLM 결과 재채점

```bash
./scripts/reproduce.sh mapush-scores --out reproduced/mapush
./scripts/reproduce.sh decplm-scores --out reproduced/decplm
```

- **MAPush**는 같은 CPU 학습 체크포인트에서 CPU·NPU가 각각 평가한 저자 환경 300개의 초기 상태 해시를 짝지은 뒤, 최초 종료 시뮬레이터 플래그를 다시 집계합니다. CPU는 **169/300**, NPU는 **159/300** 성공입니다. 영상에 선택한 환경 2에서는 CPU가 1,002스텝에 시간 제한에 도달했고 NPU가 967스텝에 성공했습니다. [저자 Isaac Gym Preview 4 기반 전체 실험 조건](../experiments/fp32-nov29/mid/README.md)
- **decPLM**은 15편의 CPU PhysX 위치·자세·속도 기록에 원래 FP32 판정 코드를 적용합니다. 5초 이후 상자의 가장 낮은 꼭짓점이 2 cm 이상 올라간 상태가 0.5초 이상 이어지고 종료까지 유지되어야 합니다. 그 구간에서 수평으로 10 cm 이상 이동하고 두 로봇이 종료 조건에 걸리지 않아야 성공입니다. 이 실험 기준으로 **4/15** 성공했습니다. 5개 조합별로 저자 가중치→CPU 1/3, CPU→CPU 1/3, CPU→NPU 0/3, NPU→CPU 1/3, NPU→NPU 1/3입니다. [FP32 판정 구현](../experiments/fp32-nov29/decplm/score_fp32.py) · [원래 정책 평가 코드](../experiments/fp32-nov29/decplm/rollout.py)

MAPush 재채점에는 Python 표준 라이브러리만 필요하며, decPLM 재채점 명령은 Python 3.12 환경에 NumPy만 설치합니다. 두 명령은 기존 시뮬레이터의 측정값을 재채점합니다. 정책을 다시 학습하거나 Isaac 물리를 다시 실행하려면 위에 링크한 원본 코드와 해당 SDK·체크포인트가 필요합니다.

## 결과 읽기

[이 명령들로 측정한 결과 JSON](../reports/reproduction-checks.json)에는 CPU·NPU별 행동 해시, 장치 호출 수, 시뮬레이션 결과와 모델별 기울기 오차가 있습니다.

시뮬레이션은 `--out` 아래에 `rollout.mp4`와 `result.json`을 씁니다. `success`는 정책의 과제 성공, `same_outcome`은 보관한 실험과의 일치를 뜻합니다. 예를 들어 Octo에서는 `success: false`와 `same_outcome: true`가 함께 나옵니다. 영상 인코더의 버전이 다르면 새 MP4의 바이트는 달라질 수 있습니다. 원본 영상의 바이트 검사는 `videos` 명령을 사용하세요.

위 런처의 범위는 VLA·조작 정책의 영상 13개에 해당하는 시뮬레이션, MAPush·decPLM 기록의 재채점, PushT 학습·rollout, ACT 배포 정책의 CPU rollout, VLA 7종의 층 기울기입니다. 21종 전체의 개별 학습·포팅 범위와 추가로 필요한 업스트림 자산은 [실험 비교표](../reports/model-comparison.csv)와 [다운로드 안내](../sources/download-sources.csv)에서 확인할 수 있습니다.
