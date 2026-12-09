"""ELU의 저장된 입력/출력 구분을 기존 라이브러리 ATen 연산으로 검사한다."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path

os.environ.setdefault('PJRT_DEVICE', 'TT')
os.environ.setdefault('XLA_STABLEHLO_COMPILE', '1')

import torch
import torch_xla
import torch_xla.debug.metrics as metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    device = torch_xla.device()
    values = [-3., -1., -.1, 0., .1, 1., 3.]
    expected = [math.exp(v) if v < 0 else 1. for v in values]
    cpu_x = torch.tensor([values])
    rows = []
    for name in ['autograd_nn_elu', 'aten_input_false', 'aten_output_true',
                 'autograd_composed_torch_ops']:
        x = cpu_x.to(device).detach().requires_grad_(True)
        if name == 'autograd_nn_elu':
            y = torch.nn.ELU()(x)
            y.backward(torch.ones_like(y))
            gradient = x.grad
        elif name == 'autograd_composed_torch_ops':
            # 진단 대조군: 기존 where/exp의 자동 미분. 사용자 정의 backward 없음.
            y = torch.where(x >= 0, x, torch.exp(x) - 1)
            y.backward(torch.ones_like(y))
            gradient = x.grad
        else:
            is_result = name == 'aten_output_true'
            saved = torch.nn.ELU()(x.detach()) if is_result else x.detach()
            gradient = torch.ops.aten.elu_backward.default(
                torch.ones_like(saved), 1., 1., 1., is_result, saved)
        torch_xla.sync(wait=True)
        actual = gradient.detach().cpu().reshape(-1).tolist()
        error = max(abs(a - e) for a, e in zip(actual, expected))
        row = {'name': name, 'gradient': actual, 'expected': expected,
               'max_abs_error': error, 'passed': error <= 3e-4,
               'device': str(gradient.device)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    result = {'checked_at': datetime.now(timezone.utc).isoformat(), 'input': values,
              'torch': torch.__version__, 'torch_xla': torch_xla.__version__,
              'cases': rows, 'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'cpu_fallback_counters': {n: metrics.counter_value(n) for n in metrics.counter_names() if n.startswith('aten::')},
              'scope': '입력을 저장한 기본 ELU와 결과를 저장한 ATen 경로의 관측 비교. 정확한 compiler pass 또는 커널 원인은 미확정.'}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
