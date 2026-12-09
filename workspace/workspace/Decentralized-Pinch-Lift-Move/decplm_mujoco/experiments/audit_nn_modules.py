"""기본 nn 모듈을 동일한 CPU fixture로 버전별·연산별 독립 검사한다.

사용자 정의 forward/backward, 기존 Backend와 npu_math는 사용하지 않는다.
각 모듈을 별도 프로세스에서 실행하므로 한 연산의 native abort가 다른 결과를
덮어쓰지 않는다. CPU float64·전송·상태·fallback을 별도로 기록한다.
"""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import torch
from torch import nn


def leaves(value, path=''):
    if isinstance(value, torch.Tensor):
        return [(path, value)]
    return [entry for index, item in enumerate(value)
            for entry in leaves(item, path + '.' + str(index))]


def map_inputs(value, device, double=False, grad=True):
    if isinstance(value, torch.Tensor):
        dtype = torch.float64 if double and value.is_floating_point() else value.dtype
        return value.detach().to(device=device, dtype=dtype).clone().requires_grad_(grad and value.is_floating_point())
    return tuple(map_inputs(v, device, double, grad) for v in value)


def digest(value):
    value = value.detach().cpu().contiguous()
    return hashlib.sha256(str((tuple(value.shape), str(value.dtype))).encode() + value.numpy().tobytes()).hexdigest()


def error(actual, expected, atol, rtol):
    actual, expected = actual.detach().cpu().double(), expected.detach().cpu().double()
    delta = (actual - expected).abs()
    index = int(delta.reshape(-1).argmax())
    mask = expected.abs() > atol
    return {'max_abs': float(delta.max()), 'rms': float(delta.square().mean().sqrt()),
            'reference_max_abs': float(expected.abs().max()),
            'passed': bool(torch.allclose(actual, expected, atol=atol, rtol=rtol)),
            'finite': bool(torch.isfinite(actual).all()),
            'sign_mismatch_above_atol': int(((actual * expected < 0) & mask).sum()),
            'worst_flat_index': index, 'worst_actual': float(actual.reshape(-1)[index]),
            'worst_expected': float(expected.reshape(-1)[index])}


def make_fixtures(path):
    torch.manual_seed(42)
    cases = []

    def add(name, module, inputs, differentiable=None):
        if isinstance(inputs, torch.Tensor):
            inputs = (inputs,)
        if differentiable is None:
            differentiable = list(range(len(inputs)))
        with torch.no_grad():
            output = copy.deepcopy(module)(*inputs)
        upstream = tuple(torch.randn_like(t) for _, t in leaves(output))
        cases.append({'name': name, 'module': module, 'inputs': inputs,
                      'differentiable': differentiable, 'upstream': upstream})

    x = torch.randn(4, 32) * 2
    x[0, :7] = torch.tensor([-3., -1., -.1, 0., .1, 1., 3.])
    activations = [
        ('ELU', nn.ELU()), ('ELU_alpha2', nn.ELU(2.)), ('CELU', nn.CELU()),
        ('SELU', nn.SELU()), ('ReLU', nn.ReLU()), ('ReLU6', nn.ReLU6()),
        ('LeakyReLU', nn.LeakyReLU()), ('PReLU', nn.PReLU()),
        ('GELU', nn.GELU()), ('GELU_tanh', nn.GELU(approximate='tanh')),
        ('Sigmoid', nn.Sigmoid()), ('Tanh', nn.Tanh()), ('SiLU', nn.SiLU()),
        ('Mish', nn.Mish()), ('Softplus', nn.Softplus()), ('Softsign', nn.Softsign()),
        ('Hardtanh', nn.Hardtanh()), ('Hardsigmoid', nn.Hardsigmoid()),
        ('Hardswish', nn.Hardswish()), ('LogSigmoid', nn.LogSigmoid()),
        ('Softmax', nn.Softmax(dim=-1)), ('LogSoftmax', nn.LogSoftmax(dim=-1)),
        ('Softmin', nn.Softmin(dim=-1)),
    ]
    for name, module in activations:
        add(name, module, x.clone())
    for left, right in [(52, 128), (128, 128), (128, 9), (104, 1)]:
        add(f'Linear_{left}_{right}', nn.Linear(left, right), torch.randn(32, left))
    add('Bilinear', nn.Bilinear(8, 8, 4), (torch.randn(4, 8), torch.randn(4, 8)))
    add('LayerNorm', nn.LayerNorm(32), torch.randn(4, 32))
    add('RMSNorm', nn.RMSNorm(32, eps=1e-5), torch.randn(4, 32))
    add('BatchNorm1d_train', nn.BatchNorm1d(32), torch.randn(8, 32))
    add('BatchNorm1d_eval', nn.BatchNorm1d(32).eval(), torch.randn(8, 32))
    add('GroupNorm', nn.GroupNorm(4, 8), torch.randn(2, 8, 8))
    add('InstanceNorm1d', nn.InstanceNorm1d(8, affine=True), torch.randn(2, 8, 8))
    a, target = torch.randn(4, 32), torch.randn(4, 32)
    for name, module in [('MSELoss', nn.MSELoss()), ('L1Loss', nn.L1Loss()),
                         ('SmoothL1Loss', nn.SmoothL1Loss()), ('HuberLoss', nn.HuberLoss())]:
        add(name, module, (a.clone(), target.clone()), [0])
    add('BCEWithLogitsLoss', nn.BCEWithLogitsLoss(), (a.clone(), torch.rand_like(a)), [0])
    add('BCELoss', nn.BCELoss(), (torch.rand_like(a) * .9 + .05, torch.rand_like(a)), [0])
    logits = torch.randn(8, 13)
    labels = torch.randint(13, (8,))
    add('CrossEntropyLoss', nn.CrossEntropyLoss(), (logits, labels), [0])
    add('NLLLoss', nn.NLLLoss(), (logits.log_softmax(-1), labels), [0])
    add('KLDivLoss', nn.KLDivLoss(reduction='batchmean'),
        (logits.log_softmax(-1), torch.randn_like(logits).softmax(-1)), [0])
    add('Conv1d', nn.Conv1d(3, 4, 3, padding=1), torch.randn(2, 3, 16))
    add('Conv2d', nn.Conv2d(3, 4, 3, padding=1), torch.randn(2, 3, 8, 8))
    for name, module in [('AvgPool2d', nn.AvgPool2d(2)), ('MaxPool2d', nn.MaxPool2d(2)),
                         ('AdaptiveAvgPool2d', nn.AdaptiveAvgPool2d((1, 1)))]:
        add(name, module, torch.randn(2, 3, 8, 8))
    add('Embedding', nn.Embedding(17, 8), torch.randint(17, (4, 8)), [])
    add('GRUCell', nn.GRUCell(8, 8), (torch.randn(4, 8), torch.randn(4, 8)))
    add('LSTMCell', nn.LSTMCell(8, 8),
        (torch.randn(4, 8), (torch.randn(4, 8), torch.randn(4, 8))))
    add('Flatten', nn.Flatten(), torch.randn(2, 3, 8, 8))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cases, path)
    print(json.dumps({'fixtures': len(cases), 'path': str(path)}, ensure_ascii=False))


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def worker(args, case):
    os.environ['TT_VISIBLE_DEVICES'] = str(args.device_id)
    os.environ['PJRT_DEVICE'] = 'TT'
    os.environ['XLA_STABLEHLO_COMPILE'] = '1'
    import torch_xla
    import torch_xla.debug.metrics as metrics
    device = torch_xla.device()
    baseline = {n: metrics.counter_value(n) for n in metrics.counter_names() if n.startswith('aten::')}
    directory = args.output / case['name']
    directory.mkdir(parents=True, exist_ok=False)
    row = {'name': case['name'], 'module': str(case['module']), 'status': 'running',
           'torch': torch.__version__, 'torch_xla': torch_xla.__version__,
           'pjrt_plugin_tt': metadata.version('pjrt-plugin-tt'), 'device_id': args.device_id,
           'input_sha256': {name: digest(t) for name, t in leaves(case['inputs'])},
           'initial_state_sha256': {name: digest(t) for name, t in case['module'].state_dict().items()},
           'upstream_sha256': [digest(t) for t in case['upstream']],
           'tolerances': {'forward_atol': 1e-4, 'forward_rtol': 1e-4,
                          'backward_atol': 3e-4, 'backward_rtol': 3e-4},
           'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    atomic_json(directory / 'result.json', row)
    phase = 'cpu_reference'
    try:
        results = {}
        for kind, target_device, double in [('cpu', 'cpu', False), ('float64', 'cpu', True),
                                             ('xla', device, False)]:
            phase = kind + '_forward'
            module = copy.deepcopy(case['module']).to(device=target_device, dtype=torch.float64 if double else torch.float32)
            inputs = tuple(map_inputs(value, target_device, double, i in case['differentiable'])
                           for i, value in enumerate(case['inputs']))
            if kind == 'xla':
                row['transfer_exact'] = all(torch.equal(t.detach().cpu(), original)
                    for (_, t), (_, original) in zip(leaves(inputs), leaves(case['inputs']))) and all(
                        torch.equal(t.detach().cpu(), case['module'].state_dict()[name])
                        for name, t in module.state_dict().items())
                assert row['transfer_exact']
            output = module(*inputs)
            ys = tuple(t for _, t in leaves(output))
            upstream = tuple(t.to(device=target_device, dtype=y.dtype) for t, y in zip(case['upstream'], ys))
            if kind == 'xla':
                torch_xla.sync(wait=True)
                assert all(torch.equal(t.cpu(), original) for t, original in zip(upstream, case['upstream']))
            values = [t.detach().cpu().clone() for t in ys]
            phase = kind + '_backward'
            torch.autograd.backward(ys, upstream)
            if kind == 'xla':
                torch_xla.sync(wait=True)
            gradient_tensors = {'input' + name: t.grad for name, t in leaves(inputs) if t.requires_grad}
            gradient_tensors.update({'parameter.' + name: t.grad for name, t in module.named_parameters()})
            gradients = {name: t.detach().cpu().clone() for name, t in gradient_tensors.items()}
            results[kind] = {'outputs': values, 'gradients': gradients,
                             'state': {name: t.detach().cpu().clone() for name, t in module.state_dict().items()}}
            if kind == 'xla':
                row['gradient_devices'] = {name: str(t.device) for name, t in gradient_tensors.items()}
        phase = 'comparison'
        row['forward'] = [error(a, b, 1e-4, 1e-4) for a, b in zip(results['xla']['outputs'], results['cpu']['outputs'])]
        row['backward'] = {name: error(t, results['cpu']['gradients'][name], 3e-4, 3e-4)
                           for name, t in results['xla']['gradients'].items()}
        row['cpu_vs_float64_forward'] = [error(a, b, 1e-4, 1e-4) for a, b in zip(results['cpu']['outputs'], results['float64']['outputs'])]
        row['cpu_vs_float64_backward'] = {name: error(t, results['float64']['gradients'][name], 3e-4, 3e-4)
                                         for name, t in results['cpu']['gradients'].items()}
        row['state'] = {name: error(t, results['cpu']['state'][name], 1e-4, 1e-4)
                        for name, t in results['xla']['state'].items()}
        row['cpu_fallback_counter_delta'] = {n: metrics.counter_value(n) - baseline.get(n, 0)
            for n in metrics.counter_names() if n.startswith('aten::') and metrics.counter_value(n) != baseline.get(n, 0)}
        all_finite = all(r['finite'] for r in row['forward'] + list(row['backward'].values()))
        matches = all(r['passed'] for r in row['forward'] + list(row['backward'].values()) + list(row['state'].values()))
        row['status'] = ('cpu_fallback' if row['cpu_fallback_counter_delta'] else
                         'nonfinite' if not all_finite else 'matched' if matches else 'numerical_difference')
        torch.save(results, directory / 'tensors.pt')
    except Exception:
        row['status'] = 'execution_error'
        row['phase'] = phase
        row['error'] = traceback.format_exc()
    row['finished_at'] = datetime.now(timezone.utc).isoformat()
    atomic_json(directory / 'result.json', row)
    (directory / 'xla_metrics.txt').write_text(metrics.metrics_report())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixtures', type=Path, required=True)
    parser.add_argument('--make-fixtures', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--case')
    parser.add_argument('--only', nargs='*')
    parser.add_argument('--device-id', type=int, default=5)
    parser.add_argument('--timeout', type=int, default=120)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.make_fixtures:
        make_fixtures(args.fixtures)
        return
    # 직접 만든 nn 모듈 fixture만 읽는다. 외부에서 받은 pickle이 아니다.
    cases = torch.load(args.fixtures, map_location='cpu', weights_only=False)
    if args.only:
        cases = [c for c in cases if c['name'] in args.only]
        assert len(cases) == len(args.only)
    if args.case:
        worker(args, next(c for c in cases if c['name'] == args.case))
        return
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'source.py.txt').write_text(Path(__file__).read_text())
    report = {'started_at': datetime.now(timezone.utc).isoformat(), 'complete': False,
              'fixture_sha256': hashlib.sha256(args.fixtures.read_bytes()).hexdigest(),
              'python': sys.executable, 'torch': torch.__version__,
              'pjrt_plugin_tt': metadata.version('pjrt-plugin-tt'),
              'cases': [], 'scope': '기본 nn의 합성 입력/FP32 대조. 전체 nn 지원·모든 입력의 보장은 아니며 수치 차이와 실행 오류/fallback을 구분한다.'}
    for case in cases:
        name = case['name']
        start = time.perf_counter()
        with (args.output / (name + '.log')).open('wb') as log:
            try:
                process = subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()),
                    '--fixtures', str(args.fixtures.resolve()), '--output', str(args.output.resolve()),
                    '--case', name, '--device-id', str(args.device_id)],
                    stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout, check=False)
                code = process.returncode
            except subprocess.TimeoutExpired:
                code = 'timeout'
        path = args.output / name / 'result.json'
        row = json.loads(path.read_text()) if path.exists() else {'name': name}
        if code != 0 or row.get('status') == 'running':
            row.update(status='timeout' if code == 'timeout' else 'process_error', exit_code=code)
        row['wall_seconds'] = time.perf_counter() - start
        report['cases'].append(row)
        atomic_json(args.output / 'result.json', report)
        print(json.dumps({'case': name, 'status': row['status'],
                          'forward_max': max((r['max_abs'] for r in row.get('forward', [])), default=None),
                          'backward_max': max((r['max_abs'] for r in row.get('backward', {}).values()), default=None)}, ensure_ascii=False), flush=True)
    report['complete'] = True
    report['finished_at'] = datetime.now(timezone.utc).isoformat()
    atomic_json(args.output / 'result.json', report)


if __name__ == '__main__':
    main()
