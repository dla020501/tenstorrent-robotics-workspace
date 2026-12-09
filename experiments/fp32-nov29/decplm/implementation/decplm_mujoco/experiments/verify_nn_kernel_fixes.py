"""기본 nn 호출을 유지한 채 수정 전·후 C++ XLA 커널을 같은 입력으로 검사한다."""
import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import traceback
import warnings

import torch


def metric(actual, expected, tolerance):
    delta = (actual.double() - expected.double()).abs()
    index = int(delta.flatten().argmax())
    return {'passed': bool(torch.allclose(actual, expected, atol=tolerance, rtol=tolerance)),
            'max_abs': float(delta.max()), 'cpu': float(expected.flatten()[index]),
            'npu': float(actual.flatten()[index]), 'flat_index': index,
            'finite': bool(torch.isfinite(actual).all())}


def fixtures():
    """난수는 CPU에서 한 번만 생성한다. 두 경로에 같은 입력·출력 기울기를 준다."""
    torch.manual_seed(20261020)
    points = torch.tensor([[-100., -20., -3., -1., -.1, 0., .1, 1., 3., 20., 100.]])
    rows = []
    for name, model in [('ELU', torch.nn.ELU()), ('CELU', torch.nn.CELU()),
                        ('SELU', torch.nn.SELU())]:
        for kind, value in [('points', points), ('random', torch.randn(32, 128))]:
            rows.append((name+'_'+kind, model, value, torch.randn_like(value) if kind == 'random' else torch.ones_like(value)))
    for alpha in [.2, 2., -.5, 0.]:
        rows.append((f'ELU_alpha_{alpha}', torch.nn.ELU(alpha), points, torch.ones_like(points)))
    for alpha in [.2, 2.]:
        rows.append((f'CELU_alpha_{alpha}', torch.nn.CELU(alpha), points, torch.ones_like(points)))
    integer = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
    rows.append(('AvgPool2d_integer', torch.nn.AvgPool2d(2), integer,
                 torch.tensor([[[[1., 2.], [3., 4.]]]])))
    pool_configs = [
        ('rectangle_multichannel', (2, 3, 6, 8), {'kernel_size': 2}),
        ('overlapping', (2, 2, 5, 7), {'kernel_size': 3, 'stride': 1}),
        ('asymmetric', (1, 2, 6, 8), {'kernel_size': (2, 3), 'stride': (2, 1)}),
        ('padded_include', (2, 2, 5, 7), {'kernel_size': 3, 'stride': 2, 'padding': 1}),
        ('padded_exclude', (1, 2, 5, 7), {'kernel_size': 3, 'stride': 2, 'padding': 1, 'count_include_pad': False}),
        ('ceil_include', (1, 2, 4, 6), {'kernel_size': 3, 'stride': 2, 'padding': 1, 'ceil_mode': True}),
        ('ceil_exclude', (1, 2, 4, 6), {'kernel_size': 3, 'stride': 2, 'padding': 1, 'ceil_mode': True, 'count_include_pad': False}),
        ('divisor_override', (1, 2, 5, 7), {'kernel_size': 3, 'stride': 2, 'padding': 1, 'divisor_override': 5}),
        ('unbatched', (2, 6, 8), {'kernel_size': 2}),
    ]
    for name, shape, options in pool_configs:
        model = torch.nn.AvgPool2d(**options)
        value = torch.randn(shape)
        rows.append(('AvgPool2d_'+name, model, value, torch.randn_like(model(value))))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device-id', type=int, default=5)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ['TT_VISIBLE_DEVICES'] = str(args.device_id)
    os.environ['PJRT_DEVICE'] = 'TT'
    os.environ['XLA_STABLEHLO_COMPILE'] = '1'
    import torch_xla
    import torch_xla.debug.metrics as counters
    from decplm_mujoco.tt_xla_nn_fixes import load, SOURCE
    torch.set_num_threads(1)
    device = torch_xla.device()
    cases = fixtures()
    torch.save(cases, args.output/'fixtures.pt')
    report = {'complete': False, 'device_id': args.device_id,
              'torch': torch.__version__, 'torch_xla': torch_xla.__version__,
              'pjrt_plugin_tt': importlib.metadata.version('pjrt-plugin-tt'),
              'validation_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'cpp_source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
              'scope': '컴파일한 로컬 ATen C++ 확장 검사. 전체 PyTorch/XLA·TT-MLIR 재빌드 검사는 아님.',
              'cases': []}
    (args.output/'source.py.txt').write_bytes(Path(__file__).read_bytes())
    (args.output/'kernel.cpp.txt').write_bytes(SOURCE.read_bytes())

    def save():
        (args.output/'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')

    def run(mode, case):
        name, model, values, upstream = case
        row = {'mode': mode, 'name': name, 'module': repr(model), 'shape': list(values.shape)}
        before = {n: counters.counter_value(n) for n in counters.counter_names() if n.startswith('aten::')}
        try:
            cpu_x = values.clone().requires_grad_(True)
            x = values.to(device).detach().requires_grad_(True)
            row['transfer_exact'] = bool(torch.equal(values, x.detach().cpu()))
            cpu_y = copy.deepcopy(model)(cpu_x)
            cpu_y.backward(upstream)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                y = copy.deepcopy(model).to(device)(x)
                y.backward(upstream.to(device))
                torch_xla.sync(wait=True)
            row['warnings'] = [str(w.message) for w in caught]
            actual_y = y.detach().cpu()
            actual_grad = x.grad.detach().cpu() if x.grad is not None else None
            row['forward'] = metric(actual_y, cpu_y.detach(), 1e-4)
            row['gradient'] = metric(actual_grad, cpu_x.grad, 3e-4) if actual_grad is not None else None
            row['gradient_device'] = str(x.grad.device) if x.grad is not None else None
            row['gradient_missing'] = actual_grad is None
            if name.endswith('_points') or name == 'AvgPool2d_integer':
                row.update(input=values.tolist(), cpu_output=cpu_y.detach().tolist(), npu_output=actual_y.tolist(),
                           cpu_gradient=cpu_x.grad.tolist(), npu_gradient=actual_grad.tolist() if actual_grad is not None else None)
            torch.save({'cpu_output': cpu_y.detach(), 'npu_output': actual_y,
                        'cpu_gradient': cpu_x.grad, 'npu_gradient': actual_grad},
                       args.output/(mode+'-'+name+'.pt'))
        except Exception:
            row['error'] = traceback.format_exc()
        row['cpu_fallback_delta'] = {n: counters.counter_value(n)-before.get(n, 0)
            for n in counters.counter_names() if n.startswith('aten::') and counters.counter_value(n) != before.get(n, 0)}
        report['cases'].append(row)
        save()
        print(json.dumps({k: row.get(k) for k in ['mode', 'name', 'forward', 'gradient', 'gradient_missing', 'cpu_fallback_delta', 'error']}, ensure_ascii=False), flush=True)

    # 기본 경로에서 명백한 문제와 비교할 입력을 먼저 기록한다.
    for case in cases:
        if case[0] in ['ELU_points', 'CELU_points', 'SELU_points', 'AvgPool2d_integer', 'AvgPool2d_rectangle_multichannel']:
            run('before', case)
    report['library'] = load(build=False)
    report['library_sha256'] = hashlib.sha256(Path(report['library']).read_bytes()).hexdigest()
    (args.output/'dispatch_after.txt').write_text('\n\n'.join(torch._C._dispatch_dump_table(n)
        for n in ['aten::elu_backward', 'aten::selu', 'aten::avg_pool2d_backward']))
    for case in cases:
        run('after', case)
    patched = [r for r in report['cases'] if r['mode'] == 'after']
    report['all_patched_gradients_passed'] = all((r.get('gradient') or {}).get('passed') and not r['cpu_fallback_delta'] for r in patched)
    report['patched_forward_failures'] = [r['name'] for r in patched if not r.get('forward', {}).get('passed')]
    report['complete'] = True
    save()


if __name__ == '__main__':
    main()
