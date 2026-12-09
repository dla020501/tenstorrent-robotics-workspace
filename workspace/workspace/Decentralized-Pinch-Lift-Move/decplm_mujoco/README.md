# CPU PhysX / MuJoCo + Tenstorrent 실행

## 논문 성능 재현 상태

논문 성능은 아직 재현하지 못했습니다. 수정한 재질의 CPU/TTNN/TT-XLA 각500회
후보 평가와 학습 전·후 실제 영상은 `http://localhost:8000/?view=reproduction`에서
확인합니다. 원본 Isaac Lab 실행, Gaussian 노이즈 표준편차, 체크포인트 변형과
공식 드롭/집계 정의가 남아 있습니다. CPU PhysX는 독립 엔진이므로 원본 실행과
같다고 표시하지 않습니다.

웹은 CPU PhysX와 실제 x8 NPU13을 기본 선택합니다. CLI에서 native 물리를 쓰려면
`--physics-engine physx`를 명시합니다. worker마다 전용 엔진을 두고 정책 추론은
부모의 선택한 CPU/NPU에서 묶습니다. MuJoCo는 이 경로에서 FK·렌더링만 처리합니다.
독립 SDK 설치 버전은 `requirements-physx-reference.txt`에 기록했습니다.

```bash
# 실제 PhysX 물리에서 체크포인트 Adam을 이어 학습하는 짧은 실행
./run_tenstorrent.sh train --backend tt-xla --device-id 13 --physics-engine physx \
  --num-envs 2 --iterations 4 --rollout-steps 256 --epochs 1 --minibatches 4 \
  --checkpoint-every 1 --eval-every 4 --eval-steps 750
```

실제 native rollout·원본 Adam의 단일 업데이트는 세 경로 모두 기존 허용치를
통과했습니다. 기존 fresh Adam1e-3 stress 실패는 별도 미해결 기록입니다.
공개 finetune27항은 원본 설정·함수의 동일 입력9조건을 통과했습니다. 이는 원본
물리 센서·환경 전체의 동등성을 검증한 결과가 아닙니다. 학습의 미니배치 순서는
공개 storage처럼 rollout당 한 순열을 모든 epoch에서 재사용합니다. 최초 episode
counter 무작위화와 RSL-RL v2.3.0의 현재 V timeout 보정·GAE도 원본 함수를 실행해
대조했습니다. 함께 reset된 정상 로봇은 공개 wrapper처럼 timeout으로 처리합니다.
`--no-random-initial-episode-length`는 초기 counter 무작위화를 끄는 진단 옵션입니다.
실제 물리/난수열·전체 원본 학습과 성능의 동등성을 뜻하지 않습니다.

시간·GAE 수정 후 CPU/TTNN/TT-XLA에서 각각8환경·64회 학습을 완료했습니다.
원본32회와 각 경로의16/64회 정책6개를 같은 CPU·같은32개 seed에서 평가했습니다.
전체 NPU64회 정책의 선속도 RMS는0.208→0.176m/s로 줄었지만 높이 MAE는
0.106→0.143m로 커졌습니다. 전체 성능 재현으로 판정하지 않습니다.
결과는 `outputs/tenstorrent/reproduction/native_contract_v3_training_summary.json`,
통계 대조는 `policy_comparison_native_v3_32.json`에 있습니다.
첫 seed42000의 원본/64회 정책 영상을 웹에 모두 표시합니다. 옆으로 누운 상자는
원점 높이가 양수일 수 있으므로 실제 USD8모서리의 바닥 이격도 따로 공개합니다.

## 2026-10-16: 전체 NPU 학습 경로 수정

FastAPI의 **NPU 전환 작업** 탭에서 변경 내용, 수정 전후 수치 오차,
실제 파라미터·기울기·Adam moment의 장치와 실행 결과를 확인할 수 있습니다.
웹 실행 설정은 TT-XLA 전체 NPU 경로를 기본으로 선택합니다.
CLI는 기존 기본값을 유지하므로 전체 NPU 학습에는 `--backend tt-xla`를 명시합니다.

```bash
./run_tenstorrent.sh train --backend tt-xla --num-envs 4 --iterations 3 \
  --rollout-steps 24 --epochs 5 --minibatches 4
./run_tenstorrent.sh eval --backend tt-xla --num-envs 1 --steps 750 --render \
  --checkpoint outputs/tenstorrent/training/checkpoint.pt
```

정책·PPO 확률/손실·역전파·gradient clipping·Adam의 수치 연산은 NPU에서 실행합니다.
CPU는 MuJoCo, 관측/보상, 샘플링·GAE·미니배치, adaptive KL 스케줄러,
optimizer step 카운터와 입출력을 처리합니다. `execution_proof()`는 실제
파라미터·기울기·Adam moment의 장치 및 CPU fallback 카운터를 검사합니다.

`npu_math.py`는 FP32 합산과 Gaussian 공유 표준편차의 미분을 명시하고,
rollout의 과거 로그확률도 같은 NPU 수식으로 계산합니다. 일반 reduction을
통과하는 합산의 수치 차이와 자동 미분 경로를 줄이기 위한 구현입니다.

기존 허용치(손실 1e-4, 기울기 3e-4, Adam 파라미터 1e-4)는 유지합니다.
하나라도 초과하면 `verify`는 실패로 종료합니다. NPU 실행 성공과 모든 CPU 대조
기준 통과는 별도이며, 아직 남은 차이를 웹에서 통과로 표시하지 않습니다.
재현 자료는 `outputs/tenstorrent/full_npu_verification/`, 실행 전체 기록은
`outputs/tenstorrent/npu_training_validation.json`에 저장합니다.
`/api/work-report`와 `/api/evidence/full-npu`에서 같은 근거를 조회할 수 있습니다.

아래의 TTNN 하이브리드 경로와 이전 TT-XLA 시험 설명도 비교 자료로 유지합니다.

원본 Isaac Lab 작업과 별도로 실행하는 **2로봇** 포트입니다. 원본 corrected USD의 Go2+D1을 변환하고, 사전 학습된 상위 운반 정책과 하위 보행 정책을 그대로 불러옵니다. 원본 `train.py`/`play.py`는 변경하지 않았습니다.

## 설치와 웹 실행

원본 기준 실행은 별도 환경이 필요합니다. 공개 commit의 수정하지 않은 코드는
`outputs/tenstorrent/reproduction/original-reference-source`에 두고,24개 LFS 파일을
공개 oid와 대조해 복사했습니다. 실제 GPU 환경의 Python에서 아래 사전 검사를
실행하면 버전·import 경로·가중치·CUDA를 읽기만 하며 미충족 시 exit2를 반환합니다.

```bash
python -m decplm_mujoco.experiments.preflight_isaaclab \
  --reference-root outputs/tenstorrent/reproduction/original-reference-source \
  --isaaclab-root /path/to/pinned/IsaacLab
```

원본 설치 스크립트는 Python3.10·Isaac Sim4.5·Torch2.5.1/cu121을 사용합니다.
실제 import되는 Isaac Lab commit과 RSL PPO/storage SHA도 검사합니다.
사전 검사 통과는 원본 시뮬레이션 실행이나 논문500회 평가의 통과가 아닙니다.
GPU에서의 실행과 Play의 headless keyboard 동작은 아직 확인하지 못했습니다.
학습 당시 env/agent 설정·정책 변형·Gaussian 표준편차·공식 drop/집계 정의도
추가로 필요합니다. 원본 실행환경과 이 설정 없이 논문 재현 완료를 선언하지 않습니다.

이 컨테이너의 `/opt/venvs/metal` 및 `/opt/venvs/forge`를 사용합니다. 시스템 드라이버·펌웨어를 변경하지 않습니다.

```bash
cd /workspace/workspace/Decentralized-Pinch-Lift-Move
./setup_tenstorrent.sh
./run_tenstorrent.sh web
```

FastAPI는 `0.0.0.0:8000`에서 실행됩니다. 같은 컨테이너에서는 `http://127.0.0.1:8000`, Docker 호스트에서는 컨테이너 IP의8000번 포트로 접속합니다. 원격 머신에서는 해당 포트를 사용 중인 연결의 포트 포워딩으로 전달해야 합니다. API 문서는 `/docs`에 있습니다.

화면에서 수치 검증, 정책 평가, PPO 학습을 시작하고, 사전 학습 가중치 또는 저장한 학습 가중치를 선택할 수 있습니다. CPU 처리 목록은 **현재 설치 버전 미지원 / NPU 우회 구현 / 구현 선택 / 시뮬레이터 구조**로 구분합니다.

## 명령행

```bash
# 실제 NPU 추론, Linear 기울기, PPO 1스텝을 CPU 기준과 대조
./run_tenstorrent.sh verify --backend ttnn

# 15초 시뮬레이션 평가 + 영상 (기본10FPS; --render-every 2로25FPS)
./run_tenstorrent.sh eval --backend ttnn --num-envs 1 --steps 750 --render

# 원본 체크포인트에서 MuJoCo PPO finetuning
./run_tenstorrent.sh train --backend ttnn --num-envs 8 --iterations 100 \
  --rollout-steps 24 --epochs 5 --minibatches 4

# 저장한 가중치로 평가. 경로는 실제 작업의 checkpoint.pt를 사용
./run_tenstorrent.sh eval --backend ttnn --checkpoint outputs/tenstorrent/training/checkpoint.pt --render

# CPU 비교 기준 / TT-XLA 실험 경로
./run_tenstorrent.sh verify --backend cpu
./run_tenstorrent.sh verify --backend tt-xla

# 핵심 관측 프레임, 분산성, timeout / GAE 계약 검증
.venv-tt/bin/python -m pytest tests/tenstorrent -q
```

`--checkpoint`는 정책 가중치와 Adam moment·step·학습률을 기본 복원합니다.
새 optimizer는 `--optimizer-mode fresh`로 명시합니다. 환경 상태·난수열까지 복원하는
정확한 resume은 제공하지 않습니다. 웹의 PPO 기본값은 rollout24, epochs5,
minibatches4입니다. 실행 기록에는 실제 설정이 저장됩니다.

## 연산 배치

| 단계 | TTNN 기본 경로 | TT-XLA 실험 경로 |
|---|---|---|
| 상위/보행 정책 추론 | NPU, 중간 텐서·가중치 캐시도 NPU | NPU |
| Linear 순전파/역전파 | NPU FP32 multiply + reduction | NPU FP32 pairwise 합산, 명시적 backward |
| ELU 학습 미분, bias 기울기 | CPU PyTorch autograd | NPU 명시적 backward |
| Gaussian log probability, PPO 손실 | CPU | NPU |
| gradient clipping, Adam | CPU | NPU |
| 샘플링, GAE, 미니배치 구성, adaptive KL scheduler | CPU | CPU |
| MuJoCo 물리, 접촉 센서, 관측/보상, I/O | CPU | CPU |

**설치된 TT-XLA의 `randperm`은 HLO→MHLO 컴파일 오류로 실패**했습니다. CPU에서 순열을 생성하는 이유입니다. Gaussian 샘플링과 ELU 정방향은 NPU에서 지원되므로, 기본 경로의 CPU 사용을 미지원으로 표시하지 않습니다.

일반 FP32 GEMM은 Tenstorrent 행렬 엔진의 TF32 입력 정밀도 때문에 사전 학습 정책과 수치 차이가 납니다. 기본 경로는 FP32 원소별 곱셈·합산을 사용하며 속도/임시 메모리 비용이 있습니다. `--native-matmul`은 차이를 비교하는 실험 옵션입니다. NPU 연산 실패 시 CPU 재시도는 없습니다.

TT-XLA 원본 ELU/reduction backward에서 CPU와 기울기 불일치를 관측했고 명시적 backward로 보완했습니다. 전체 PPO의 loss/Adam 수치 정합성은 여전히 기본 경로 기준을 통과하지 못했으므로 **실험용**입니다. 현재 검증 보고서와 원래 실패 사례는 웹에서 확인할 수 있습니다.

## 시뮬레이션 계약과 차이

- actor는 각 로봇의52개 로컬 관측, critic은 같은 `[agent0 관측52, agent1 관측52]`104개 관측을 받습니다. 보행 정책은45개 관측을 받습니다.
- 물리200Hz, 상위/하위 정책50Hz. 상위9개 액션은 속도3 + 팔6, 보행 정책 출력은 다리12개입니다.
- 박스의 루트는 바닥 중심이며 높이 명령은 박스 바닥의 상승량입니다. 보상27개와 가중치에는 제어 간격0.02를 곱합니다.
- 원본 학습의 quaternion `abs` 노이즈와 PLAY 하위 보행 노이즈 설정을 보존합니다.
- source ContactPad의 `-inf` COM과0 관성은 원래 두 상자의 치수·질량으로 재계산했습니다. 원본의 유효한 링크 질량/관성·충돌 형상은 보존했습니다.
- PhysX/MuJoCo의 접촉·마찰 결합·implicit actuator는 정확히 같지 않습니다. 원본의 팔 최대 속도 제한을 완전히 재현하지 않았습니다.
- 링크 질량·COM·마찰·joint parameter randomization, 외력 이벤트, terrain curriculum 및 별도 N-robot play는 아직 이식하지 않았습니다. 상위 다리 관측 그룹 내부 순서는 원본 USD 순서 기준이며 Isaac 런타임 대조는 미검증입니다.
- 초기 quaternion velocity 상태는 유효한 identity로 수정했습니다. 접촉력은 접촉별 force norm의 합과 최근3 물리 스텝을 사용하므로 PhysX 센서와 완전히 같지 않습니다.

현재 프로그램의 실행/기울기 검증과 원래 논문 운반 성공률·학습 수렴은 별도입니다. 평가의 명시적 성공 조건은 박스 바닥>.08m, 양쪽 패드 접촉≥.1N가 .5초 지속되는 것이며, 운반은 추가로 XY>.1m 이동을 요구합니다. 이 지표를 논문의 성공 조건과 같다고 주장하지 않습니다.

## 기록과 재생성

웹 작업은 `outputs/tenstorrent/jobs/<id>/` 아래에 `job.json`, `status.json`, `metrics.jsonl`, `result.json`, 로그, 체크포인트, 영상으로 저장됩니다. CLI 기본 출력은 `verification/`, `training/`, `evaluation/`입니다. `--output-dir`로 별도 디렉터리를 지정하면 이전 기록을 보존할 수 있습니다. 같은 기본 디렉터리에서 다시 실행하면 결과 파일은 갱신됩니다.

로봇 메시(약67MiB)는 원본 USD에서 재생성하며 Git 추적 대상에서 제외했습니다.

```bash
.venv-tt/bin/python -m decplm_mujoco.convert_assets
.venv-tt/bin/python decplm_mujoco/assets/validate_conversion.py
```

`assets/conversion_audit.json`, `assets/validation_audit.json`은 링크/형상/관성의 원본 대조 근거입니다. 자산 출처는 `assets/ATTRIBUTION.md`에 있습니다.

### x8 장치 두 개에서 하이브리드 / 전체 NPU 병렬 비교 (2026-10-16)

웹의 **하이브리드 ↔ NPU 비교** 탭에서 두 경로의 진행 상황, 평균 보상,
학습 전 영상과 중간 평가 영상을 확인할 수 있습니다. 각 장치를 따로 예약하므로
한 장치의 작업이 다른 장치의 학습을 막지 않습니다. 동일 장치의 중복 실행은 거부합니다.

현재 실행은 실제 PCIe x8 링크인 장치 5 (`0000:06:00.0`, TTNN)와
장치 13 (`0000:46:00.0`, TT-XLA)을 사용합니다. `x8`은 PCIe 링크 폭이며
각 학습은 칩 하나를 사용합니다. 환경 수 4, seed 42, 원본 체크포인트,
rollout 24, epochs 5, minibatches 4, 학습 1,000회를 두 경로에 동일하게 적용합니다.
기존에 짧게 추가 학습한 서로 다른 가중치를 비교 시작점으로 사용하지 않습니다.
원본의 optimizer 상태는 이어받지 않고 두 Adam 모두 새로 시작합니다.

학습 전 평가를 병렬로 수행한 뒤 학습으로 넘어갑니다. 10회마다 체크포인트,
100회마다 별도 환경에서 750 제어 스텝(15초) 평가와 영상을 저장합니다.
평가는 각 학습 프로세스 안에서 순차 실행하며 학습 환경의 상태는 유지합니다.
따라서 영상은 실시간 학습 화면이 아니라 해당 시점의 정책 평가입니다.

`POST /api/comparisons`로 같은 실행을 생성할 수 있고,
`POST /api/comparisons/{id}/stop`은 두 프로세스에 정상 중지를 요청합니다.
실행 설정·초기 가중치 SHA256·장치 연결 폭은
`outputs/tenstorrent/comparisons/{id}/comparison.json`에 저장합니다.
실제 텐서 배치는 각 학습 작업의 `execution_proof.json`에 남습니다.
웹 서버를 재시작해도 독립 비교 프로세스와 작업 기록은 유지됩니다.

전체 NPU의 엄격한 CPU 수치 정합성은 아직 미통과입니다. 병렬 실행 성공이나
유한한 학습 지표만으로 운반 성공·학습 수렴을 주장하지 않습니다.

#### 반복 평가 중 TTNN 캐시 충돌 수정 (2026-10-16)

첫 병렬 비교는 하이브리드 600회째 중간 평가에서 `128 vs 12` broadcast
오류가 발생했고, 비교 실행기가 NPU only도 정상 중지했습니다(완료된 학습 79회,
80회째 일부 optimizer 업데이트). 이전 체크포인트·로그·영상은 삭제하지 않았습니다.

원인은 캐시가 Python 파라미터 객체의 `id`와 `_version`만 비교한 데 있습니다.
평가 모델이 소멸한 뒤 객체 ID가 재사용되면 다른 파라미터의 NPU 텐서를
반환할 수 있었습니다. 이제 약한 참조로 같은 객체인지 확인하고 버전도 검사합니다.
소멸한 모델의 캐시도 해제합니다. 같은 크기·다른 값의 충돌도 검사하므로
shape 오류 없이 잘못된 가중치가 섞이는 경우까지 방지합니다.

수정 후 23개 자동 검사와 실제 장치 5번의 반복 모델 교체 대조 42개를
통과했습니다. 실제 대조 최대 절대 오차는 `1.564621925354004e-7`입니다.
근거는 `outputs/tenstorrent/cache_recovery_validation/hardware.json`에 있습니다.
이전 학습의 중간 평가와 부분 업데이트를 새 비교에 섞지 않도록 원본 가중치와
새 Adam으로 두 경로를 재시작했습니다. 새 비교에는 `restart_of`와
`recovery_note`가 기록되고 웹에 표시됩니다.

### 웹 작업 이력과 실제 코드 대조

**문제·해결 과정** 탭(`/?view=history`)에는 환경 포트·수치 대조·역전파·
전체 NPU PPO·검증 실패 상태·CPU 배치·웹 접속·병렬 실행·캐시 오류·재시작을
문제→원인→조치→검증→남은 차이 순서로 기록합니다. 진행률은 실제 작업 기록에서
갱신하며, NPU 수치 정합성의 남은 실패도 표시합니다.

각 파일은 상대/절대 경로, 수정 설명, 함수명과 현재 줄 번호, SHA256,
현재 소스·이전 보관본·unified diff를 제공합니다. 이전 보관본은
`history_snapshots/before_full_npu/`에 코드 텍스트와 manifest로 보존했습니다.
이 대조본은 **전체 NPU 수정 직전** 상태이며 최초 작성본이 아닙니다.
그 전에 이미 있던 코드의 변경 이력을 diff로 재구성하지 않습니다.
`policy.py` 등 대조본과 같은 파일은 변경 없음으로 표시합니다.
원본 `drail_extensions/.../mdp/rewards.py`는 파일별 예외로 공개 git commit
`b6be5668f09b2838c99c3976fc34489149ab589c`와 대조하며 웹에 다른 기준임을 표시합니다.

`GET /api/history`, `GET /api/history/files/{file_id}`,
`GET /api/history/files/{file_id}/raw`, `GET /api/history/baseline`으로 같은 기록을
조회할 수 있습니다. 코드 조회는 등록된 파일 ID에만 허용합니다.

### 활성 목표: 논문 성능 재현

`/?view=reproduction`은 논문 V–VI절의 조건과 현재 충족 여부를 보여 줍니다.
논문 성능 재현 여부는 아직 **false**입니다. 이전 1,000회 실행의 완료와 구분합니다.
공개 코드와 논문의 critic 설명도 구분합니다. 공개 runner와 체크포인트에는
공유 critic 하나가 있으므로 이를 포트만의 차이로 단정했던 설명을 정정했습니다.

원본 체크포인트(iteration 1074)의 학습률은 1.5e-5입니다. 이전 코드는 새 Adam을
1e-3에서 시작했고 첫 20개 업데이트의 평균 KL이 약271.8로 커졌습니다.
동일 rollout 대조에서 학습률만 낮추면 약0.055, 원본 Adam까지 복원하면
약0.0755였습니다. 이제 `train`은 기본적으로 체크포인트의 Adam·학습률을
복원합니다. `--optimizer-mode fresh --learning-rate .001`로 이전 초기 설정을
명시적으로 재현할 수 있습니다. 환경·RNG까지 복원하는 정확한 resume은 아닙니다.

```bash
.venv-tt/bin/python -m decplm_mujoco.reproduction
.venv-tt/bin/python -m decplm_mujoco.experiments.diagnose_initial_update
```

현재 호스트에는 NVIDIA GPU와 원본 Isaac Lab 런타임이 없습니다. 독립
ovphysx CPU 경로를 별도 환경에서 검사합니다. 이는 원본 Isaac Sim 4.5 기반 Isaac Lab과
엔진 버전·이벤트 설정이 달라, 원본 런타임 성능 재현으로 표시하지 않습니다.

```bash
python -m venv .venv-physx
.venv-physx/bin/python -m pip install -r requirements-physx-reference.txt
.venv-tt/bin/python -m decplm_mujoco.physx_reference_scene
.venv-physx/bin/python -m decplm_mujoco.experiments.probe_physx_reference
PYTHONPATH="$PWD/.venv-tt/lib/python3.12/site-packages:/opt/venvs/metal/lib/python3.12/site-packages" \
 .venv-physx/bin/python -m decplm_mujoco.experiments.evaluate_physx_reference
.venv-tt/bin/python -m decplm_mujoco.experiments.render_physx_recording
```

동역학·접촉은 ovphysx가 수행하고, 관측용 순기구학·영상만 MuJoCo를 사용합니다.
최초 진단은 최대0.1186m까지 올라갔다가 내려왔습니다. 이후 angular drive의
PD 계수를 Nm/rad에서 Nm/degree로 변환하고 원본 task의 solver 4/0, 자체 충돌,
감쇠, 속도 제한, box contact offset과 물리 schema를 적용했습니다. 최초 결과도
`physx_reference/evaluation/`에 그대로 남깁니다.

수정 후 2kg 박스·vx 0.2m/s·높이 0.2m·이동 전 5초 대기·14초 진단에서
CPU seed 42/43/44의 최종 x는1.114/0.806/0.855m, 바닥 높이는10.0/10.3/9.8cm였습니다.
TTNN(NPU 5)과 TT-XLA(NPU 13)는1.062/1.046m 이동 후13.9/12.8cm를 유지했습니다.
두 NPU 추론 모두 CPU fallback은 없고 물리는 CPU PhysX입니다. 추가 학습 없이
공개 정책을 사용했습니다. **상위 관측 노이즈·동역학 무작위화·500회 평가가
빠진 고정 조건 진단**이므로 논문 성능 재현을 달성한 결과로 보지 않습니다.

2kg 장면과 진단 결과는 `physx_reference/scene-task-nominal-2kg.usda`,
`evaluation-task-2kg-seed42/`, `evaluation-task-2kg-ttnn/`,
`evaluation-task-2kg-tt-xla/`에 있습니다. 실제 qpos·접촉력·영상·진단 전후 대조와
optimizer 근거는 `outputs/tenstorrent/reproduction/`과 웹에서 확인합니다.

### 무작위 명령·배포 노이즈의 반복 평가

`evaluation_protocol.py`는 2로봇 배포의 quaternion `abs`와 N로봇 배포의 `add`를
구분합니다. 노이즈는 공개 코드의 uniform 범위이며 논문의 미공개 Gaussian
표준편차를 임의로 대신하지 않습니다. 같은 step을 다시 읽어도 잡음을 다시
뽑지 않으며 명령·물리·상위 노이즈 난수열을 분리합니다.

질량·관성·gain·형상별 마찰을 적용한 뒤 엔진에서 값을 다시 읽어 검사합니다.
공유 material을 수정하면 여러 shape가 같은 마지막 값으로 변했기 때문에,
무작위화용 장면은 shape별 재질을 분리합니다. body-local 외력은 현재 방향으로
변환하여 다음 event까지 매 physics step 적용합니다. 원본 45도 roll/pitch와
자기 몸체 접촉 필터를 실패 감시에 사용합니다.

```bash
.venv-tt/bin/python - <<'PY'
from decplm_mujoco.physx_reference_scene import build_scene
from decplm_mujoco.paths import OUTPUTS
build_scene(OUTPUTS/'reproduction/physx_reference/scene-evaluation-randomized-2kg.usdc',
            box_mass=2.,unique_materials=True)
PY
PYTHONPATH="$PWD/.venv-tt/lib/python3.12/site-packages:/opt/venvs/metal/lib/python3.12/site-packages" \
 .venv-physx/bin/python -m decplm_mujoco.experiments.batch_physx_evaluation \
 --scene outputs/tenstorrent/reproduction/physx_reference/scene-evaluation-randomized-2kg.usdc \
 --output outputs/tenstorrent/reproduction/evaluation_batches/new-cpu-evaluation \
 --backend cpu --episodes 500 --workers 8 --seed 42000
```

TTNN은 같은 명령에 `--backend ttnn --device-id 5`를 사용합니다. TT-XLA는
`/opt/venvs/forge/bin/python`과 다음 환경 경로를 사용합니다.
`PYTHONPATH="$PWD:$PWD/.venv-physx/lib/python3.12/site-packages:$PWD/.venv-tt/lib/python3.12/site-packages"`
`PJRT_DEVICE=TT XLA_STABLEHLO_COMPILE=1`을 지정하고 `--backend tt-xla --device-id 13`을
사용합니다. 각 실행은 서로 다른 새 output 경로가 필요합니다. 환경은 별도 CPU
프로세스들이 담당하고 정책 요청만 한 장치에서 묶습니다. 자동 CPU 재시도는 없습니다.

`batch.json`은 실제 진행, `summary.json`은 완료된 모든 episode의 집계입니다.
각 episode의 `randomization.json`, `measurements.json`, `policy_io.npz`, `state.npz`를
보존합니다. 추적 구간 전 실패도 분모에서 빼지 않습니다. 5초 이후 COM 속도 RMS,
높이 MAE/RMS, 2/5cm 판정의 민감도와 95% 구간을 표시하지만 **논문 metric 정의와
확인된 값은 아닙니다**. 원본 엔진·Gaussian std·정책 변형·box 크기 차이도 남아 있습니다.

### MuJoCo 손목 목표각 범위 수정

원본은 손목 6번에 -2.35rad 목표를 줄 수 있지만 실제 관절 하한은 약-1.217rad입니다.
기존 변환은 모터 목표도 물리 joint limit에서 잘라, 한계에서 원본과 다른 토크를
냈습니다. `convert_assets.py`의 변환과 장면 삽입에서 action clip과 joint limit을
구분했습니다. 기존 자산 파일은 수정하지 않고 장면 삽입 시에도 올바른 범위를
적용하므로 실행 중인 PhysX 평가의 관측 모델 파일은 그대로 보존합니다.

`diagnose_mujoco_controls`의 실제 엔진 대조에서 같은 자세·속도·-2.35rad 입력에
기존 토크는0Nm, 수정 후 토크는-9.8Nm였습니다. 고정 명령 진단의 최대 높이는
약9.7→17.8cm로 달라졌으나 최종에는 두 조건 모두 내려놓았습니다. 수정 후 팔 속도가
원본 150deg/s 제한을 넘는 차이도 관측됐으므로 성능 재현으로 판정하지 않습니다.

### 보상·접촉 설정의 추가 대조

공개 `frame_keypoint_velocity_reward_timed`는 부모 함수를 호출할 때 점 개수와
std 등을 빠뜨려 N로봇 설정의 3개·0.3 대신 기본값 1개·0.1로 계산했습니다.
keyword 전달로 수정했고 공개 git 원본과 수정본을 직접 실행한 결과는
`reproduction/reward_contract.json`에 있습니다. 이미 학습된 공개 가중치의
학습 과정이 이 수정으로 바뀌는 것은 아닙니다.

웹의 보상 선택기 또는 `--reward-profile finetune_plus_configured_constellation`은
기존 finetune 27항에 공개 N로봇의 contact·base velocity 두 항을 추가합니다.
학습과 평가에 같은 선택이 전달되며 `reward_spec.json`을 저장합니다.
이 실험 프로필을 원본 전체 N로봇 보상이나 논문 보상과 같다고 간주하지 않습니다.
논문의 contact span 0.5m·cube edge 0.1m와 달리 공개 helper의 half-extent는
1.0m·0.2m를 생성하고, 음의 MSE 대신 tanh/평균 L2를 사용합니다.
CPU 1회 업데이트에서 두 항의 활성화와 유한한 학습 값을 확인했으나 성능은 미검증입니다.

MuJoCo는 자체 충돌을 켜고 nominal 로봇 마찰 0.5가 지면과 max 결합되어
1.0으로 바뀌지 않게 재질 우선순위를 수정했습니다. 실제 8개 발/바닥 접촉의
마찰을 엔진에서 확인합니다. `diagnose_mujoco_physics`의 네 조합 진단에서는
마찰 변경에 따라 궤적이 크게 달라졌지만, 양쪽 pad로 8cm 이상 유지한 시간은
모두 0초였습니다. box 원점 z는 회전 시 최저 모서리 높이와 다르므로 순간
높이를 운반 성공으로 해석하지 않습니다. `environment_spec.json`에 물리 설정과
팔 속도 제한·솔버·마찰 결합의 남은 차이를 저장합니다.

### 독립 PhysX 재질 결합 수정

첫 500회 평가 장면에는 원본 지면·payload의 multiply 결합 설정이 빠져 있었습니다.
마찰계수 readback은 같아도 SDK의 기본 average 결합 때문에 실제 조건은 달랐습니다.
`material_contract.json`에 원본 설정·이전/수정 장면 바인딩·SHA를 기록했습니다.
원래 CPU/TTNN 각500회와 TT-XLA 208회는 진단으로 보존합니다. 오류 확인 후
이전 XLA 평가를 중단했고 새 `scene-evaluation-material-v2-2kg.usdc`의 CPU 8회
pilot을 완료했습니다. 새 평가는 별도 output·코드 snapshot을 사용합니다.
이전 결과와 합쳐 성공률을 계산하지 않습니다.

### 보상 좌표계와 native 입력 대조

`env.py`의 operation 위치 거리를 world XY에서 base XY로 수정했습니다.
첫 회전 history도 원본 zero history의 차분 결과0과 맞췄습니다.
`audit_finetune_reward_frames`는 수정 직전 파일·현재 파일·실제 원본 보상 클래스를
첫 스텝·몸체 기울기·몸체만 회전하는 입력에서 대조합니다. 첫 스텝 최대 가중 오차
0.1571과 기울기 오차0.01이 각각0과8.7e-19로 줄었습니다. 회전속도의 world
좌표계는 기존에도 올바른 것으로 확인했습니다. 네 항의 검사이며 전체 보상
동등성을 뜻하지 않습니다. 원본 quaternion 함수64개 입력도 SciPy와 대조합니다.

`PhysXRewardEnv`는 관측용 MuJoCo 모델의 토크를 사용하지 않습니다. 마지막5ms
관절 속도 차이, 원본 ImplicitActuator의 포화된 PD 추정 토크, 실제 PhysX COM
가속도를 보상에 공급합니다. nominal/무작위 두 조건 각20스텝에서 원본 함수 대비
최대 토크 차이는2.44e-14Nm, SDK 가속도와 마지막5ms 속도 차이 오차는6.26e-7
였습니다. 토크 추정값을 실제 drive force 측정값으로 부르지 않습니다.

진단 클래스의 reset·병렬 rollout 제한은 아래 PhysXTrainingEnv/PhysXVectorEnv로
해소했습니다. 전체27항 동등성은 아직 추가 검증 대상입니다. 현재500회 추론 평가는 시작 당시 보존한 코드를 계속 사용하며
이 보상 수정으로 재학습한 결과가 아닙니다.

`probe_native_ppo`는 실제 PhysX 24 control step·48샘플로 원본 Adam/lr의 CPU
PPO update를 한 번 실행합니다. `native_ppo_reference/rollout.pt`와
`cpu_update.pt`를 보존하며 `verify_native_ppo`는 같은 입력을 CPU/NPU에서
재생합니다. CPU 재생은 손실·기울기·업데이트 가중치의 오차0을 확인했습니다.
기존 fresh Adam 1e-3 stress 검사와 구분하며 episode reset을 포함하지 않는
0.48초 진단이므로 장기 native 학습이나 성능 재현으로 표시하지 않습니다.

웹에는 현재 material-v2 평가의 첫 episode(seed42000) CPU/TTNN/TT-XLA
실제 자세 영상을 추가했습니다. 동일 seed를 사용한 사실과 실제 무작위화
요청값·각 readback 통과·quaternion 잡음·명령/외력 대조는 별도로 공개합니다.

### 실제 CPU PhysX의 반복 학습

웹의 물리 환경 선택기에서 `CPU PhysX`를 선택하거나 CLI에
`--physics-engine physx`를 지정합니다. 각 CPU worker가 native 물리·보상·reset을
담당하고 보행 정책 요청만 부모 CPU/NPU에서 batch 처리합니다. worker는 NPU를
별도로 열지 않습니다. checkpoint와 `environment_spec.json`에 실제 엔진을 기록합니다.

```bash
.venv-tt/bin/python -m decplm_mujoco.cli train --backend ttnn --device-id 5 \
 --physics-engine physx --num-envs 2 --iterations 4 --rollout-steps 256 \
 --epochs 1 --minibatches 4 --eval-every 4 --eval-steps 750
```

실제 nominal/무작위 reset 각각4회, worker2개의 partial reset·오류 전달·정리
검사를 통과했습니다. startup 질량·관성·재질은 episode 간 유지하고, reset gain은
기본 gain에서 다시 뽑습니다. actor 노이즈를 이중으로 적용하지 않습니다.
pinned Isaac Lab의 함수형 interval timer가 reset에서 유지되는 행동도 직접 검사했습니다.
NumPy와 원본 torch의 난수열 bitwise 일치는 주장하지 않습니다.

CPU/TTNN 두 환경의 짧은2회 update는8개 episode 경계와 유한한 가중치를
확인했습니다. 기본15초·4회 update 후의 평가 영상도 웹에 제공합니다.
논문의2048환경·curriculum·Gaussian 조건·정책 변형과 성능은 미검증입니다.

같은 실제 PhysX rollout48샘플·원본 Adam/lr의 TTNN5 대조에서 손실 오차는
8.49e-7, 갱신 파라미터 최대 오차는2.98e-8로 기존 허용치를 통과했습니다.
이 결과는 기존 fresh Adam 1e-3 stress 검사의 실패와 구분합니다.

### 정지 중 drift와 운반 카운터

기존 평가 proxy는 명령을 보지 않고10cm XY 이동을 운반으로 세었습니다.
새 평가는 활성 이동 명령의 방향으로 투영한 거리를 확인하고, 정지 중 이동은
`uncommanded_displacement_events`로 구분합니다. 과거 raw 파일은 바꾸지 않습니다.
CPU/TTNN native4회 후 정지 평가의 raw 운반 카운터는0/1이었으며, 명령 운반은
모두0입니다. TTNN의1은 drift이고 최종 box 높이는 약0.0008m였습니다.
이는 논문의 공식 성공·드롭 정의를 구현했다고 주장하는 지표가 아닙니다.


### 기본 PyTorch·TT-XLA 독립 수치 대조 (2026-10-19)

`experiments/audit_stock_torch_xla.py`는 기존 Backend/npu_math를 import하지 않습니다.
기본 nn.Linear·nn.ELU·자동 미분을 같은 PyTorch의 CPU/XLA와 CPU float64로
대조하고 입력·가중치·출력 기울기 전송도 확인합니다. 새 출력 디렉터리를 지정합니다.

```bash
/opt/venvs/forge/bin/python -u decplm_mujoco/experiments/audit_stock_torch_xla.py \
  --device-id 5 --compile-mode default --output /tmp/decplm-stock-xla-new
TT_VISIBLE_DEVICES=5 /opt/venvs/forge/bin/python \
  decplm_mujoco/experiments/repro_stock_elu_xla.py
```

기본·기존 HiFi4/FP32 설정의7개씩은 동일 입력과 결과를 보였습니다. 정확한
이진값 Linear는 통과했으나 나머지6개는 기존 허용치를 넘었습니다. 기본 ELU는
x=-3·출력 기울기1에서 CPU0.049787/NPU-2를 반환했습니다. 저장 입력(False)
ATen 경로는 실패하고 저장 출력(True) 경로와 where/exp 자동 미분은 통과했습니다.
이는 현재 설치된 PyTorch2.11/TT-XLA2.9개발판/PJRT1.4 조합의 독립 최소 재현입니다.
정확한 lowering/호환성/커널 원인은 미확정이고 NPU 하드웨어 결함 판정이 아닙니다.
원시 입력·출력·기울기와 소스 SHA는 `outputs/tenstorrent/reproduction/stock_torch_xla_20261019`에 있습니다.


### 최신 공개 배포본과 기본 nn52개 대조 (2026-10-19)

공식 GitHub latest 및 패키지 인덱스 확인 결과 기존 설치1.4.0은 최신 배포본이
아니었습니다. 최신 공개 wheel `1.5.0.dev20260831000501`을 별도 venv에 설치해
동일한 NPU5와 고정된 fixture로 재검사했습니다. main HEAD는 배포본 이후에도
변경됐으며 이번 검사는 main 소스 빌드 결과가 아닙니다.

`experiments/audit_nn_modules.py`는 기본 nn52개를 연산별 프로세스에서 검사합니다.
CPU float64·전송·실제 출력/기울기·state·fallback을 기록하며 원시 fixture를 재사용합니다.

```bash
/opt/venvs/forge/bin/python decplm_mujoco/experiments/audit_nn_modules.py \
  --make-fixtures --fixtures /tmp/decplm-nn-fixtures.pt
/opt/venvs/forge/bin/python decplm_mujoco/experiments/audit_nn_modules.py \
  --fixtures /tmp/decplm-nn-fixtures.pt --output /tmp/decplm-nn-new --device-id 5
```

두 런타임이 `/tmp/tt_pjrt_system_descriptor`를 공유하는 충돌을 관측해 최신 병렬
결과를 제외하고 영향을 받을 수 있는 기존 구간도 순차로 다시 검사했습니다.
모듈별 값·최신 버전·원시 기록과 제외/대체 범위는
`outputs/tenstorrent/reproduction/stock_nn_extended_20261019`에 저장합니다.
실행 오류·CPU fallback과 허용치 초과를 구분하고, 비미분 경계점의 subgradient
선택 차이도 별도로 확인합니다. 모든 nn 또는 모든 입력의 지원을 보장하지 않습니다.


### 실행 코드 공개와 SELU 진단 (2026-10-20)

웹의 각 연산에서 실행 코드를 열면 당시 보관 원본·소스 SHA·실행 명령·저장
fixture를 확인할 수 있습니다. 한국어 주석본은 별도 읽기용 파일이며 AST가
원본과 같은지 검사했습니다. 당시 오류가 있던 코드는 보관 원본에서 지우지 않습니다.

`diagnose_selu_autograd_xla.py`는 기본 SELU의 입력 기울기 누락을 재현합니다.
기본 where/expm1으로 산식을 구성한 경로와 프로세스 한정 AutogradXLA 등록 후의
nn.SELU 경로는 고정값·무작위32×128·±100 검사에서 기울기 최대차이2.384e-7로
통과했습니다. 등록 해제 후에는 기본 경로의 누락이 다시 나타났습니다.
설치 파일은 수정하지 않았고, 이 결과를 기존52개 기본 연산의 성공으로 바꾸지 않습니다.

```bash
outputs/tenstorrent/reproduction/stock_nn_extended_20261019/latest-venv/bin/python \
  decplm_mujoco/experiments/diagnose_selu_autograd_xla.py \
  --device-id 5 --output /tmp/decplm-selu-new-output
```

처음 진단의 Library with 문 미지원은 진단 코드 오류였습니다. 생성/해제를 명시한
v2의 기록과 원본 코드가 `outputs/tenstorrent/reproduction/selu_autograd_20261020_v2`
에 있으며, 최초 시도도 별도 디렉터리에 보존했습니다.

### 기본 nn 오류의 배포 소스 위치

웹의 논문 재현 탭에서 **확인된 오류의 TT-XLA 코드 위치**를 펼치거나 ELU/CELU·SELU·AvgPool2d 행의 **TT-XLA 해당 코드**를 누릅니다. 두 배포 휠의 PyTorch/XLA 빌드 커밋별 파일·함수·행번호·공식 링크·원문 SHA와 한국어 설명을 제공합니다.

- ELU: `XLANativeFunctions::elu_backward`가 저장 입력/출력 플래그를 하위 함수에 전달하지 않습니다. `BuildEluBackward`는 출력 기준 식을 사용하므로 기본 입력 `-3`에서 기울기 `-2`를 계산합니다. CELU도 같은 입력 저장 경로를 사용합니다.
- SELU: `codegen/xla_native_functions.yaml`의 순전파 등록과 별도 AutogradXLA 등록을 구분합니다. 실제 dispatcher와 임시 등록/해제 실험에서 미분 경로의 공백을 확인했습니다.
- AvgPool2d: `avg_pool2d_backward`에서 `BuildAvgPoolNdBackward`와 `xla::AvgPoolGrad`로 이어집니다. 추가 추적에서 TT-MLIR 내부 패딩의 좌표 순서 오류를 확인했습니다. 아래 직접 수정 절에 수정·검증 범위를 기록합니다.

확인된 ELU·SELU 위치는 TT-XLA와 함께 배포된 `tenstorrent/pytorch-xla` 프런트엔드입니다. TT-XLA 저장소 자체나 NPU 하드웨어의 특정 커널 오류로 일괄 표현하지 않습니다. 원문은 `outputs/tenstorrent/reproduction/nn_source_mapping_20261020/sources/`, 분석은 같은 폴더의 `report.json`에 보존합니다. 기존 측정값·설치 라이브러리를 변경하지 않으며 NPU 재실행도 하지 않습니다.

소스 게시 자료 재생성:

```bash
.venv-tt/bin/python -m decplm_mujoco.experiments.publish_nn_upstream_sources
```

### 직접 수정한 XLA 코드와 검증용 실행 환경

2026-10-20에는 배포 휠과 같은 커밋의 소스를 별도 checkout에서 수정했습니다. `outputs/tenstorrent/reproduction/nn_kernel_fixes_20261020/`의 `report.json`과 웹의 **로컬 코드 수정** 카드에 수정 과정, 실패한 중간 시도, upstream 파일11개의 전후 원문·SHA·diff, 실행 코드와 CPU/NPU 실측값을 공개합니다.

- PyTorch/XLA: ELU의 `is_result`를 끝까지 전달하고 입력·출력 저장 미분식을 구분합니다. 미분 계수와 플래그를 IR 해시에 포함합니다. SELU 순전파 전용 등록을 제거해 합성 자동 미분을 유지합니다. 추가 회귀 검사에서 찾은 `Celu` IR의 `alpha` 해시 누락도 수정했습니다.
- TT-MLIR: `StableHLOToTTIROpPadOpConversionPattern`의 내부 패딩 좌표를 마지막 축부터 증가시킵니다. 기존 루프가 NPU 패딩 반례3개와 정확히 일치했으며 수정한 실제 C++ 루프를 추출·컴파일한123조건은 독립 기준을 통과했습니다.
- 실행용 로컬 C++: `decplm_mujoco/csrc/tt_xla_nn_fixes.cpp`를 컴파일해 XLA 커널로 등록합니다. AvgPool2d는 기본 연산으로 합산하고 backend 내부의 뷰 대신 `slice_copy`/`view_copy`를 사용합니다. 첫 수정본의 추가 차이는 이 뷰 처리도 수정해야 사라졌습니다. 임시 동기화·Python 호출은 최종 C++에서 제거했습니다.

**전체 PyTorch/XLA·TT-MLIR 수정 휠을 재빌드한 것은 아닙니다.** 실제 NPU 검증 대상은 로컬 ATen C++ 확장입니다. FP32의22개 구성, 원래 저장된4개 fixture, 계수 변경·inplace 경로를 포함한 회귀 검사4개가 통과했습니다. 수치 대조의 aten:: CPU fallback 증가는0이며 기울기는 XLA에 있습니다. 모든 dtype·변형·성능·논문 재현을 보장하지 않습니다.

기존 `/opt/venvs/forge`와 최신 원본 배포 환경은 그대로 두었습니다. 수정본은 아래 별도 환경의 `.pth`에서 자동으로 등록됩니다. 기본 `nn.ELU()`·`nn.CELU()`·`nn.SELU()`·`nn.AvgPool2d()` 호출은 그대로 사용합니다.

```bash
TT_VISIBLE_DEVICES=5 outputs/tenstorrent/reproduction/nn_kernel_fixes_20261020/patched-venv/bin/python your_script.py
```

이 환경은 현재 workspace의 최신 원본 패키지와 컴파일한 확장을 참조합니다. 검증한 버전 조합이 다르거나 수정본 로드에 실패하면 원본 커널로 조용히 계속하지 않고 종료합니다. 로컬 C++ 재빌드 명령은 다음과 같습니다.

```bash
PATH=/opt/venvs/metal/bin:$PATH outputs/tenstorrent/reproduction/stock_nn_extended_20261019/latest-venv/bin/python -m decplm_mujoco.tt_xla_nn_fixes
```

전체 스택용 소스 패치는 `pytorch-xla.patch`, `tt-mlir.patch`로 제공합니다. TT-MLIR의 원본 lit 실행과 전체 스택 재빌드는 미실행입니다. 원래52개 기본 연산의 배포본 결과는 **수정 전 기록**으로 보존하고, 수정 후의 값을 별도 표로 표시합니다.

2026-10-20 추가 수정에서는 `sum`/`mean`의 합산 정밀도도 검사했습니다. FP32 누산·HiFi4 옵션만으로는 큰 차이가 남아, 같은 C++ 확장에 `sum`, `sum.dim_IntList`, `mean`, `mean.dim`을 FP32 `slice_copy`·덧셈의 이진 트리로 등록했습니다. 실제 NPU에서 계산하며 기본 자동 미분과 `torch.optim.Adam`을 유지합니다. TTNN 원본 합산 커널 자체를 재빌드한 것은 아닙니다.

`outputs/tenstorrent/reproduction/nn_reduction_fix_20261020/report.json`과 웹 카드에 수정 diff·한국어 주석 코드·실패 과정·수치가 있습니다. 합산 축·길이·역전파 50개, 기존 nn 구성 22개, 기본 Adam 10회와 회귀 검사 4개가 통과했습니다. 기존 검사와 허용 오차를 유지했으며, Adam의 최대 손실 차이는 `0.0047016143798828125`에서 `2.384185791015625e-7`로 줄었습니다. FP32 차이가 모두 0인 것은 아니므로 남은 차이와 FP64 대조값도 보존합니다. 이 검사가 모든 dtype·fused 연산·성능 또는 논문 재현을 보장하지는 않습니다.

원본 배포 휠의 TT-Metal 커밋 `d5f9bc4a43b1287523458f1af6a470c6b2adc180`에서 `ttnn/cpp/ttnn/operations/reduction/generic/device/reduce_op.cpp:136`의 정밀도 선택은 AVG·MAX만 포함하고 SUM을 누락합니다. 실제 컴파일 IR의 `mean`은 `ttnn.sum`과 스케일 곱입니다. `tt-metal-sum-fp32.patch`에는 SUM 경로 선택과 row-major 전달을 추가했으며, 이 원본 TT-Metal 패치의 전체 재빌드·실행은 하지 않았습니다. 위 NPU 통과 결과와 이 패치의 검증 상태를 구분합니다.
