# RDT2-FM on Tenstorrent Blackhole

좌우 RGB 이미지, 지시문, 20차원 로봇 상태를 받아 24 × 20 동작 시퀀스를 생성한다. 배치 크기는 1이다. RDT2-VQ 체크포인트를 시각·언어 백본으로 쓰고 RDT2-FM 액션 전문가로 연속 동작을 예측하는 공개 FM 구성을 구현했다. 독립적인 VQ 토큰 생성 및 RVQ 디코딩은 별도 모델 경로다.

## 현재 워크스페이스에서 실행

```bash
cd /workspace/workspace/ttest/rdt2-tenstorrent
source workspace-env.sh
timeout 900 /opt/venvs/metal/bin/python compare_policy.py
timeout 480 /opt/venvs/metal/bin/python compare_expert.py
```

이 환경은 Galaxy의 물리 칩 2를 프로세스 안에서 장치 0으로 연다. TTNN 0.79.0 휠에 들어 있는 커널 소스와 전용 JIT 캐시를 사용한다. 새로 받은 백본과 프로세서, 추가 파이썬 의존성은 여유 공간이 있는 `/data/s2/minseok/ttest-fresh`에 있다. FM 가중치는 공식 리비전의 Hugging Face 캐시를 읽는다.

다른 머신에서는 Blackhole에서 동작하는 TTNN 0.79.0 환경에 PyTorch, torchvision, Pillow, NumPy, transformers 4.51.3, timm 1.0.15, tokenizers 0.21.4, huggingface-hub 0.34.4가 필요하다. Hugging Face 캐시에 약 18 GB의 가중치 공간을 확보한 뒤 다음을 실행한다. FP32 백본과 CPU 기준 모델을 함께 올리는 검증에는 호스트 메모리 48 GiB 이상을 권장한다.

```bash
python fetch_checkpoints.py
PYTHONPATH=upstream python compare_policy.py
```

## 자신의 관측으로 추론

```python
from PIL import Image
import torch
import ttnn

from policy import RDT2FM

device = ttnn.open_device(device_id=0)
try:
    policy = RDT2FM(device, "checkpoints")
    state = torch.load("state.pt", map_location="cpu", weights_only=True)  # 20 values
    action = policy.predict_action(
        Image.open("left.png"), Image.open("right.png"),
        "Pick up the orange block.", state,
    )
    print(action.shape)  # torch.Size([24, 20])
finally:
    ttnn.close_device(device)
```

반복 호출할 때 같은 `policy` 인스턴스를 사용한다. 상태 벡터는 upstream의 좌·우 UMI 표현 순서를 따른다. 재현하려면 `noise=`에 같은 `[1, 24, 20]` 텐서를 전달한다. 반환값은 공개 action normalizer로 역변환한 CPU FP32 텐서다.

## 연산 배치

- **호스트**에서 두 이미지를 좌→우로 결합하고 공식 프로세서로 패치와 토큰을 만든다. 위치·마스크·시간 인코딩 상수도 호스트에서 준비한다.
- **NPU**에서 패치 투영, 비전 블록 32개, 윈도/전체 어텐션, 패치 병합, 텍스트 임베딩과 causal prefill을 실행한다. 비전 윈도 마스크는 패치의 원래 순서에서 계산한다. FM에 필요한 Qwen 0–13층의 키·값을 장치에 유지한다.
- **NPU**에서 상태·액션 어댑터, 액션 블록 14개, 최종 투영과 5회 Euler 갱신을 실행한다. 출력만 호스트로 가져와 역정규화한다.
- 시각·언어 가중치는 층별로 장치로 전송하고 액션 전문가 가중치는 장치에 유지한다. 정확도 검증용 구현이며 처리량과 실시간 제어 주기는 측정 대상에서 제외했다.

## 수치 검증

`compare_policy.py`는 원본 Transformers Qwen과 원본 RDT2 PyTorch 모델을 CPU FP32로 실행한다. TTNN 모델은 동일한 공개 가중치, 합성 스테레오 이미지, 지시문, 상태, 초기 잡음으로 독립 추론한다. 매 출력 원소에 대해 `abs(NPU - CPU) <= atol + rtol * abs(CPU)`를 검사한다. 기본 기준은 `atol = rtol = 0.005`다. 이 수치는 이식 검증용으로 정한 허용오차다.

`compare_expert.py`는 백본을 분리해서 검사한다. 37개 토큰 중 일부를 마스킹하고 층별로 다른 고정 K/V를 사용해 GQA 헤드 순서, 외부 K/V, 마스크 및 샘플러를 함께 검증한다.

검증 시 두 해상도의 합성 관측에서 각 480개 원소가 기준을 통과했다. 다음 파일로 각 동작의 좌표까지 대조할 수 있다.

| 카메라 한 대당 해상도 | 시드 | 최대 절대오차 | 평균 절대오차 | RMSE |
| --- | ---: | ---: | ---: | ---: |
| 112 × 112 | 123 | 0.00223148 | 0.00042543 | 0.00058654 |
| 384 × 384 | 456 | 0.00234616 | 0.00044744 | 0.00060526 |

[원소별 CPU·NPU 값과 차이](results/actions.csv) · [허용오차 및 검증 지표](results/parity.json)

## 출처

- CPU 기준 코드와 Apache-2.0 라이선스는 `upstream/`에 원형 그대로 포함했다. [thu-ml/RDT2, 0797b4c](https://github.com/thu-ml/RDT2/tree/0797b4c65e588e088d41602685e00dc2bc95852f)
- 백본, 액션 전문가, 전처리기와 역정규화 가중치 리비전은 `fetch_checkpoints.py`에 고정했다. [RDT2-VQ](https://huggingface.co/robotics-diffusion-transformer/RDT2-VQ/tree/ec7e7f3aa4259224481c3cbd5816cc3f35354bec) · [RDT2-FM](https://huggingface.co/robotics-diffusion-transformer/RDT2-FM/tree/f803808e3f79c77bba8bb4f3326e83d04e60783a)
- TTNN Qwen 비전·언어 모델과 FP32 행렬곱 구현을 참조했다. [tenstorrent/tt-metal](https://github.com/tenstorrent/tt-metal/tree/870f8ca892c9654c1ff0e374d626e329aba74c54/models/tt_dit/encoders/qwen25vl)
- 장치 사용, 논리 시퀀스 길이, Q/K/V 패킹, 정확도 점검은 Tenstorrent의 스킬 지침을 참조했다. [tenstorrent/skills, fb21b80](https://github.com/tenstorrent/skills/tree/fb21b800c5b4aa6351efd9110b7bc3d4eaae74f3)

이 호스트의 물리 칩 0에서는 장치 초기화 스모크 테스트가 시간 초과됐다. 위 표는 물리 칩 2에서 재실행해 얻은 결과다.

## 공개 가중치 폐루프 rollout

ACT의 `bimanual_viperx_ee_transfer_cube.xml` 장면에 CPU와 NPU용 MuJoCo 환경을 각각 만든다. 양팔 손목 카메라(224 × 224, 수직 시야각 85°)를 매번 다시 렌더링하고, 각 환경에서 예측한 24개 동작을 30 Hz로 실행한 뒤 다시 추론한다. 시드 42, 같은 큐브 초기 위치와 청크별 동일한 잡음을 사용한다. RDT2-FM 공식 배포 코드처럼 상태 입력은 20차원 영벡터다. 손목 영상과 현재 손의 실측 자세가 폐루프 피드백에 사용된다.

동작 해석은 오른팔 10개, 왼팔 10개 채널 순서다. RDT2의 6D 회전을 행렬로 복원하고 청크 시작 시점의 손 자세를 기준으로 상대 동작을 해석한다. 시뮬레이터에서는 손끝을 ViperX 링크의 +X 15 cm 지점에 두고, 정책의 +X/ +Y/ +Z를 링크의 −Y/ −Z/ +X에 맞췄다. 공식 tracker→policy와 tracker→TCP 오프셋을 적용하고, 목표 폭 0–0.088 m를 ACT 그리퍼 제어 범위에 선형 대응시켰다. 이 좌표·카메라 설정은 이번 교차 로봇 실험을 위해 정한 값이다. [RDT2 배포 코드](https://github.com/thu-ml/RDT2/blob/0797b4c65e588e088d41602685e00dc2bc95852f/deploy/inference_real_fm.py) · [ACT 과제와 보상](https://github.com/tonyzhaozh/act/blob/742c753c0d4a5d87076c8f69e5628c79a8cc5488/ee_sim_env.py)

현재 워크스테이션에서 아래 명령으로 재현할 수 있다. `aloha_assets`는 ACT 리비전 `742c753`의 `assets/` 링크다. MuJoCo 3.3.7과 소프트웨어 EGL 렌더링을 사용한다.

```bash
cd /workspace/workspace/ttest/rdt2-tenstorrent
source workspace-env.sh
export PYTHONPATH="$PYTHONPATH:/data/s2/minseok/ttest-fresh/rollout-deps"
TT_VISIBLE_DEVICES=3 MUJOCO_GL=egl timeout 7200 /opt/venvs/metal/bin/python -u rollout.py
```

- [요약](results/rollout/summary.json), [CPU·NPU 영상](results/rollout/rollout.mp4), [600스텝 좌표와 보상](results/rollout/trajectory.csv), [청크별 오차와 관측 해시](results/rollout/chunks.csv)를 저장한다. 과제 성공 기준은 에피소드 중 ACT 전달 보상 4 도달이다.
- [동작 원본](results/rollout/actions.npz)의 `cpu`와 `npu`에는 각자 생성한 영상으로 예측한 동작이 들어 있다. `cpu_on_npu_images`에는 NPU가 실제로 본 영상과 같은 잡음으로 CPU가 다시 예측한 동작이 들어 있다. 이 마지막 배열과 `npu`를 비교하면 궤적 분기로 생기는 입력 차이를 제외할 수 있다.
- [체크포인트 SHA-256](results/rollout/checkpoints.sha256)으로 가중치를 확인할 수 있다. [장면 점검 결과](results/rollout/scene_control.json)는 ACT 스크립트 정책과 좌표 변환 단위 검사를 별도로 실행한 기록이다.

[첫 관측의 좌우 손목 카메라 영상](results/rollout/initial_wrist_views.png)도 확인할 수 있다.

장면 대조 실험은 같은 시뮬레이터에서 ACT의 원본 `PickAndTransferPolicy`로 400스텝(50 Hz)을 실행한다. 실행 환경에 위 ACT 저장소와 `pyquaternion`, `dm-control`, `h5py`가 추가로 필요하다. 현재 호스트의 명령은 다음과 같다.

```bash
cd /workspace/workspace/ttest/rdt2-tenstorrent
source workspace-env.sh
p=/data/s2/minseok/ttest-fresh
PYTHONPATH="$PYTHONPATH:$p/act:$p/rollout-deps:$p/act-control-deps" MUJOCO_GL=egl /opt/venvs/metal/bin/python check_rollout_scene.py
```

**실측 결과 (시드 42)**. 20초 동안 25개 청크와 600개 제어 스텝을 실행했다. NPU가 본 영상으로 CPU 출력을 다시 계산해 비교한 12,000개 값 모두 허용오차를 통과했다. 최대 절대오차는 0.00301617, 평균 절대오차는 0.00047099였다. 독립적으로 실행한 두 환경의 손 위치 간격은 최대 왼손 4.38 cm, 오른손 5.12 cm였다. CPU와 NPU의 최고 보상은 각각 0/4로, 양쪽 모두 큐브 전달에 실패했다. 같은 시드에서 ACT 스크립트 제어기는 1/4, 별도 시드 2에서는 4/4를 기록했다.

이 실행에서는 물리 칩 2의 초기화가 시간 초과되어 물리 칩 3을 사용했다. 공유 CPU 부하로 실행 시간이 최초 40분 제한을 넘어 감시 시간을 연장했다. 외부 timeout의 종료 코드는 124였으며, 모델은 25회 계산을 마치고 결과를 저장한 뒤 장치를 닫았다. 저장된 배열, 600개 궤적 행, 20초 영상 200프레임을 별도로 확인했다.
