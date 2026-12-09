"""코드 변경 설명과 실제 장치 검증 결과를 FastAPI에 제공한다."""
from .paths import OUTPUTS
from .status import read_json


def work_report():
    validation = read_json(OUTPUTS / 'npu_training_validation.json', {})
    original = read_json(OUTPUTS / 'xla_verification/result.json', {})
    current = read_json(OUTPUTS / 'full_npu_verification/result.json', {})
    before = original.get('ppo_step', {})
    after = current.get('ppo_step', {})
    proof = current.get('npu_execution', {})
    return {
        'title': 'PPO 학습을 NPU로 옮긴 작업',
        'validation': validation,
        'before': {'loss_error': before.get('loss_abs_error'),
                   'gradient_error': max((x['max_abs_error'] for x in before.get('parameters', [])), default=None),
                   'adam_error': max((x['adam_max_abs_difference'] for x in before.get('parameters', [])), default=None)},
        'after': {'loss_error': after.get('loss_abs_error'),
                  'gradient_error': max((x['max_abs_error'] for x in after.get('parameters', [])), default=None),
                  'adam_error': max((x['adam_max_abs_difference'] for x in after.get('parameters', [])), default=None),
                  'adam_same_gradient_error': after.get('adam_same_gradient_max_abs_error'),
                  'strict_parity_passed': after.get('parity_passed')},
        'execution_proof': proof,
        'changes': [
            {'title': '신경망과 역전파', 'file': 'backend.py',
             'detail': 'Linear·ELU의 명시적 미분을 사용합니다. 가중치와 기울기를 XLA 장치에 유지합니다.'},
            {'title': 'PPO 확률·손실 합산', 'file': 'npu_math.py',
             'detail': '로그확률·엔트로피·손실을 두 항씩 FP32로 합산합니다. 합산과 공유 std의 미분을 직접 정의합니다.'},
            {'title': '과거·현재 확률의 일관성', 'file': 'train.py',
             'detail': 'rollout의 과거 로그확률과 PPO 업데이트의 현재 로그확률을 같은 NPU 수식으로 계산합니다.'},
            {'title': '기울기 clipping과 Adam', 'file': 'npu_math.py / train.py',
             'detail': '기울기 norm·clipping과 Adam moment·가중치 갱신은 NPU에서 실행합니다. Python step 카운터는 호스트 제어입니다.'},
            {'title': '실제 실행 위치 감사', 'file': 'backend.py / verify.py',
             'detail': '파라미터·기울기·Adam moment의 실제 device와 CPU fallback 카운터를 검사합니다. 잘못된 배치는 실패 처리합니다.'},
            {'title': '검증 결과를 숨기지 않는 상태 표시', 'file': 'verify.py / web/app.py',
             'detail': 'PPO 손실·기울기·Adam의 기존 허용치를 유지합니다. 하나라도 초과하면 검증을 실패로 표시합니다.'},
        ],
        'placement': [
            {'operation': 'Actor / Critic / 보행 정책', 'device': 'NPU', 'detail': '정책 순전파'},
            {'operation': 'Linear / ELU / Gaussian 역전파', 'device': 'NPU', 'detail': '명시적 미분과 FP32 합산'},
            {'operation': 'PPO 손실·기울기 clipping', 'device': 'NPU', 'detail': '확률비, clipping, entropy, value loss'},
            {'operation': 'Adam moment·가중치 갱신', 'device': 'NPU', 'detail': 'exp_avg / exp_avg_sq / parameter'},
            {'operation': 'MuJoCo 물리·영상', 'device': 'CPU', 'detail': '로봇·물체 접촉과 렌더링'},
            {'operation': 'Rollout·GAE·샘플링·스케줄러', 'device': 'CPU', 'detail': '현재 포트의 데이터 및 실행 제어'},
        ],
        'evidence': [
            {'label': '전체 실행 검증', 'url': '/api/evidence/full-npu'},
            {'label': '수정 전 수치 대조', 'url': '/artifacts/xla_verification/result.json'},
            {'label': '수정 후 수치 대조', 'url': '/artifacts/full_npu_verification/result.json'},
        ],
        'limits': [
            'NPU에서 실행된다는 것과 CPU 기준 수치 대조 통과는 각각 검사합니다.',
            '짧은 PPO 실행과 평가 영상은 학습 수렴이나 논문 운반 성공률의 재현을 증명하지 않습니다.',
            'MuJoCo 포트의 접촉·센서·randomization 차이는 기존 호환성 탭에 기록합니다.',
        ],
    }
