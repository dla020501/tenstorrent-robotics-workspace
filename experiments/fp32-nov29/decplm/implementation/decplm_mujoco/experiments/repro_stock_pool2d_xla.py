"""정수 4×4 입력으로 기본 2×2 pooling의 출력과 역전파를 비교한다."""
import argparse
import copy
import importlib.metadata as metadata
import json
import os
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.environ.setdefault('PJRT_DEVICE', 'TT')
    os.environ.setdefault('XLA_STABLEHLO_COMPILE', '1')
    import torch_xla
    device = torch_xla.device()
    values = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
    upstream = torch.tensor([[[[1., 2.], [3., 4.]]]])
    report = {'input': values.tolist(), 'upstream': upstream.tolist(),
              'pjrt_plugin_tt': metadata.version('pjrt-plugin-tt'), 'cases': []}
    for name in ['AvgPool2d', 'MaxPool2d']:
        cpu_x = values.clone().requires_grad_(True)
        x = values.to(device).detach().requires_grad_(True)
        cpu = getattr(torch.nn, name)(2)
        model = copy.deepcopy(cpu).to(device)
        cpu_y, y = cpu(cpu_x), model(x)
        cpu_y.backward(upstream)
        y.backward(upstream.to(device))
        torch_xla.sync(wait=True)
        row = {'name': name, 'cpu_output': cpu_y.detach().tolist(),
               'xla_output': y.detach().cpu().tolist(),
               'cpu_gradient': cpu_x.grad.tolist(), 'xla_gradient': x.grad.cpu().tolist(),
               'forward_max_abs': float((y.detach().cpu() - cpu_y.detach()).abs().max()),
               'backward_max_abs': float((x.grad.cpu() - cpu_x.grad).abs().max())}
        report['cases'].append(row)
        print(json.dumps(row), flush=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
