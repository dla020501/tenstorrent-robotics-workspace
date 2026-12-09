"""대표 고정값으로 기본 활성화 함수를 재현하고 경계점 차이를 분리한다."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path

import torch
from torch import nn


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device-id', type=int, default=5)
    args = parser.parse_args()
    os.environ['TT_VISIBLE_DEVICES'] = str(args.device_id)
    os.environ['PJRT_DEVICE'] = 'TT'
    os.environ['XLA_STABLEHLO_COMPILE'] = '1'
    import torch_xla
    import torch_xla.debug.metrics as metrics
    device = torch_xla.device()
    values = [-8., -6., -3., -1., -.1, 0., .1, .5, 1., 2., 3., 4., 6., 8., 12., 16.]
    boundaries = {'ReLU6': [0., 6.], 'Hardtanh': [-1., 1.],
                  'Hardsigmoid': [-3., 3.], 'Hardswish': [-3., 3.],
                  'PReLU': [0.], 'SELU': [0.]}
    report = {'checked_at': datetime.now(timezone.utc).isoformat(), 'input': values,
              'torch': torch.__version__, 'torch_xla': torch_xla.__version__,
              'pjrt_plugin_tt': metadata.version('pjrt-plugin-tt'), 'device_id': args.device_id,
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'cases': []}
    for name in ['ELU', 'CELU', 'Tanh', 'Mish', 'ReLU6', 'Hardtanh',
                 'Hardsigmoid', 'Hardswish', 'PReLU', 'SELU']:
        cpu = getattr(nn, name)()
        model = copy.deepcopy(cpu).to(device)
        cpu_x = torch.tensor([values], requires_grad=True)
        x = torch.tensor([values], device=device, requires_grad=True)
        cpu_y, y = cpu(cpu_x), model(x)
        cpu_y.backward(torch.ones_like(cpu_y))
        y.backward(torch.ones_like(y))
        torch_xla.sync(wait=True)
        cpu_g = cpu_x.grad.reshape(-1).tolist()
        actual_g = x.grad.cpu().reshape(-1).tolist() if x.grad is not None else None
        row = {'name': name, 'cpu_output': cpu_y.detach().reshape(-1).tolist(),
               'xla_output': y.detach().cpu().reshape(-1).tolist(),
               'cpu_gradient': cpu_g, 'xla_gradient': actual_g,
               'nondifferentiable_boundary_inputs': boundaries.get(name, [])}
        if actual_g is not None:
            outside = [abs(a - b) for v, a, b in zip(values, actual_g, cpu_g)
                       if v not in boundaries.get(name, [])]
            row['backward_max_abs_outside_boundary'] = max(outside)
            row['all_gradient_differences_only_at_boundaries'] = (
                max(abs(a - b) for a, b in zip(actual_g, cpu_g)) > 3e-4 and max(outside) <= 3e-4)
        else:
            row['missing_input_gradient'] = True
        row['cpu_parameter_gradients'] = {n: p.grad.tolist() for n, p in cpu.named_parameters()}
        row['xla_parameter_gradients'] = {n: p.grad.cpu().tolist() if p.grad is not None else None
                                          for n, p in model.named_parameters()}
        report['cases'].append(row)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps({'case': name, 'outside_boundary_gradient_error': row.get('backward_max_abs_outside_boundary'),
                          'missing_gradient': row.get('missing_input_gradient', False)}, ensure_ascii=False), flush=True)
    report['cpu_fallback_counters'] = {n: metrics.counter_value(n) for n in metrics.counter_names() if n.startswith('aten::')}
    report['complete'] = True
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
