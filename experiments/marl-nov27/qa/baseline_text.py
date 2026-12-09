from pathlib import Path
import json
study=Path('/data/s2/minseok/marl-nov27')
dat=study/'mid'
def get(path):
    return json.loads((dat/path).read_text())
cpu=get('author_runs/author-original-trained-cpu-seed0.json')['count']
tt=get('author_runs/author-original-trained-xla-seed0.json')['count']
a=get('eval-original-cpu.json')['success']
b=get('eval-original-xla.json')['success']
s=f"""같은 평가기로 **학습 전 공개 가중치**도 다시 평가했다. 300환경에서 CPU {cpu}/300, TT-XLA {tt}/300이었고, 별도 16환경에서는 CPU {a}/16, TT-XLA {b}/16이었다. 이후 CPU 학습·CPU 평가가 169/300, NPU 학습·NPU 평가가 168/300이었다. 이번 고정 배치에서 10회 갱신으로 장기 성능이 개선됐다는 근거는 얻지 못했다. 11월 25일 공개 가중치 측정에 사용한 TTNN과 이번 TT-XLA는 다른 추론 경로다.

원인 분리를 위해 같은 공개 가중치와 실제 관측 1,600개에서 중간 actor 출력을 비교했다. 원래 PyTorch 연산을 사용한 TT-XLA의 CPU 대비 원시 출력 MAE는 29.98, 선형층만 수정하면 30.38, LayerNorm만 수정하면 0.06276, 둘을 함께 수정하면 4.56×10⁻⁶이었다. 최종 경로의 스케일·클리핑 후 구동 명령 MAE는 4.59×10⁻⁸이었다. 같은 실패가 다른 그래프나 칩 전체에서 발생한다고 일반화할 수는 없다."""
(study/'qa/mid-extra.md').write_text(s)
