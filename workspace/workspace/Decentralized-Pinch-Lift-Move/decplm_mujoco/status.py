"""Placement decisions distinguish missing support, compiler faults and choices."""
import json
from .paths import ROOT, OUTPUTS, ASSETS

ROWS = [
 {'id':'full-npu','name':'수정한 전체 NPU PPO 경로','placement':'NPU','category':'supported','status':'실행·배치 검사','reason':'TT-XLA에서 정책, PPO 손실, Gaussian/Linear/ELU 미분, clipping 및 Adam moment 갱신을 실행합니다. 실제 장치 배치와 CPU 대조 결과는 NPU 전환 작업 탭에서 별도로 확인합니다.','evidence':'/api/work-report'},
 {'id':'npu-probability','name':'PPO 확률·공유 std 기울기 합산','placement':'NPU','category':'workaround','status':'명시적 FP32 합산','reason':'과거와 현재 로그확률에 동일한 NPU 수식을 사용합니다. 일반 reduction 대신 두 항씩 합산하고 공유 표준편차의 미분도 명시합니다.','evidence':'decplm_mujoco/npu_math.py'},
 {'id':'physics','name':'MuJoCo 물리·접촉·관절 제어','placement':'CPU','category':'architecture','status':'구조상 CPU','reason':'사용 중인 MuJoCo C 엔진 mj_step은 CPU에서 실행됩니다. Tenstorrent 물리 커널은 이 포트에서 구현하지 않았습니다.','evidence':'decplm_mujoco/env.py:step'},
 {'id':'inference','name':'상위 정책·하위 보행 정책 추론','placement':'NPU','category':'supported','status':'NPU 구현','reason':'TTNN FP32 multiply + sum + bias + ELU를 사용합니다. 중간 활성값과 가중치는 NPU에 두며 결과만 CPU 시뮬레이터로 회수합니다.','evidence':'decplm_mujoco/backend.py:Backend.predict'},
 {'id':'backward','name':'Linear 순전파·입력/가중치 역전파','placement':'NPU','category':'supported','status':'NPU 구현','reason':'TTNN FP32 곱셈·합산으로 y=xW, dX=dYW, dW=dYᵀX를 명시적으로 계산합니다. 오류 발생 시 CPU로 재시도하지 않습니다.','evidence':'decplm_mujoco/backend.py:_TTLinearFunction'},
 {'id':'tf32','name':'일반 GEMM의 FP32 수치 정합성','placement':'NPU','category':'workaround','status':'NPU 우회 구현','reason':'행렬 엔진의 입력 유효 정밀도 때문에 기존 GEMM은 CPU와 차이가 납니다. 기본 경로는 SFPU FP32 곱셈·합산이며 속도·메모리 비용이 있습니다. --native-matmul은 비교 실험용입니다.','evidence':'support/evidence.json'},
 {'id':'elu','name':'학습 ELU와 bias 미분 (TTNN 기본 경로)','placement':'CPU','category':'choice','status':'명시적 구현 선택','reason':'PyTorch autograd와 연동하기 위해 원소별 ELU/bias 미분은 CPU에 둡니다. ELU 순전파가 Tenstorrent에서 미지원인 것은 아닙니다.','evidence':'decplm_mujoco/backend.py:TTLinear'},
 {'id':'loss','name':'PPO 확률·clipping·entropy·손실 (TTNN)','placement':'CPU','category':'choice','status':'검증 우선 경로','reason':'기본 TTNN 하이브리드 경로는 PyTorch 손실을 CPU에서 미분합니다. TT-XLA 경로는 이 연산을 NPU에서 실행하지만 수치 정합성은 실험 단계입니다.','evidence':'decplm_mujoco/train.py:ppo_loss'},
 {'id':'adam','name':'Adam·gradient clipping (TTNN)','placement':'CPU','category':'choice','status':'명시적 구현 선택','reason':'기본 경로는 CPU 파라미터와 torch.optim.Adam을 유지합니다. TT-XLA에서는 optimizer도 NPU에 배치합니다. NPU optimizer 자체가 없다는 의미는 아닙니다.','evidence':'decplm_mujoco/train.py:train'},
 {'id':'randperm','name':'TT-XLA randperm / 미니배치 순서','placement':'CPU','category':'unsupported','status':'설치 버전 미지원','reason':'torch.randperm(32, device=xla:0)가 현재 PJRT 1.4.0에서 HLO → MHLO 변환 오류로 실패했습니다. 모든 백엔드에서 CPU permutation을 명시적으로 생성합니다.','evidence':'support/xla_randperm.json'},
 {'id':'xla-backward','name':'TT-XLA 원본 ELU·reduce 역전파','placement':'NPU','category':'workaround','status':'컴파일러 우회·실험','reason':'원본 compiled ELU backward 및 일반 reduce 경로에서 CPU 기준 기울기 불일치를 관측했습니다. 명시적 Linear/ELU backward와 pairwise FP32 합산을 구현했습니다. 전체 PPO는 아직 실험 경로입니다.','evidence':'support/xla_custom_elu_raw_gradients.json'},
 {'id':'sampling','name':'정책 Gaussian 노이즈 샘플링','placement':'CPU','category':'choice','status':'재현성 선택','reason':'현재 학습은 CPU RNG로 샘플을 생성합니다. 별도 NPU Normal.sample 시험은 성공했으므로 미지원으로 분류하지 않습니다.','evidence':'support/evidence.json'},
 {'id':'gae','name':'Rollout 저장·GAE·환경 초기화','placement':'CPU','category':'choice','status':'시뮬레이터 연동','reason':'CPU 환경 상태와 보상에서 GAE 및 미니배치를 구성합니다. 네트워크로 전달할 때만 NPU에 올립니다.','evidence':'decplm_mujoco/train.py:collect_rollout'},
 {'id':'web','name':'FastAPI·영상·체크포인트 I/O','placement':'CPU','category':'architecture','status':'서버·입출력','reason':'웹, 파일 저장과 MuJoCo 렌더링은 호스트 작업입니다. 정책 신경망의 CPU 대체 연산에는 포함하지 않습니다.','evidence':'decplm_mujoco/web/app.py'},
]

PORT_NOTES = [
 {'name':'원본 Go2+D1 자산','status':'검증 완료','detail':'26 링크·18 관절. USD의 물리 링크, 질량, 관성, 충돌 형상과 메시를 변환했습니다. 형상/관성 대조 결과는 자산 검증 보고서에 있습니다.'},
 {'name':'ContactPad 원본 관성','status':'명시적 수정','detail':'원본 COM=-inf 및 0 관성을 원래 두 상자의 치수와 질량0.1kg에서 재계산했습니다.'},
 {'name':'관측·액션·보상','status':'부분 대조 / 성능 미검증','detail':'actor52, critic104, lower45와 27개 보상을 이식했습니다. 상위 joint 순서는 독립 CPU PhysX DOF와 대조했고, action clip과 physical joint limit을 혼동한 모터 목표각을 수정했습니다. 원본 Isaac Lab 보상·동역학 대조는 미완료입니다.'},
 {'name':'PhysX ↔ MuJoCo 접촉','status':'동등성 미검증','detail':'마찰 결합 방식·접촉 솔버·implicit actuator가 다릅니다. 원본 팔 최대 속도의 직접 대응 제한과 PhysX 전체 trajectory 정합성은 구현되지 않았습니다.'},
 {'name':'학습 randomization','status':'부분 이식','detail':'기본 pose, 팔 reset, contact frame, 명령, 관측 노이즈를 이식했습니다. 링크 질량/관성·COM·마찰·joint parameter randomization, 외력 이벤트와 terrain curriculum은 아직 이식하지 않았습니다.'},
 {'name':'센서 초기값·접촉력','status':'명시적 차이','detail':'초기 quaternion velocity 상태는 유효한 identity로 초기화합니다. 접촉력은 MuJoCo 접촉별 force norm 합과 최근3 물리 스텝을 사용하므로 PhysX force-vector 센서와 정확히 같지는 않습니다.'},
 {'name':'로봇 수','status':'2로봇 환경','detail':'현재 포트는 원본의2로봇 학습·평가 환경입니다. 별도의 N-robot play 환경은 아직 이식하지 않았습니다.'},
 {'name':'분산 정책','status':'보존','detail':'추론 actor는 에이전트별 로컬52 관측만 받습니다. 학습 critic만 두 에이전트의104 관측을 받습니다.'},
 {'name':'성공률·수렴','status':'실제 실행 결과로만 표시','detail':'코드가 실행되는 것과 원래 운반 성능을 재현하는 것은 별도입니다. 짧은 검증을 수렴이나 논문 성공률로 표시하지 않습니다.'},
]


def read_json(path,default=None):
    try: return json.loads(path.read_text())
    except (OSError,ValueError): return default


def compatibility():
    return {'rows':ROWS,'port_notes':PORT_NOTES,'asset_validation':read_json(ASSETS/'validation_audit.json'), 'support_evidence':read_json(OUTPUTS/'support/evidence.json'), 'no_silent_cpu_retry':True}
