"""포트/사용자 정의 autograd 없이 기본 PyTorch와 TT-XLA를 직접 비교한다.

CPU와 NPU는 같은 Python/PyTorch를 사용한다. 같은 가중치·입력·출력 기울기를
전송하고, 기본 nn.Linear/nn.ELU의 자동 미분을 검사한다. 손실 reduction,
optimizer, 시뮬레이터, 기존 Backend.prepare와 npu_math는 사용하지 않는다.
실패는 관측 결과이며 하드웨어/컴파일러 결함이라는 원인 판정이 아니다.
"""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import traceback

import torch
from torch import nn


def tensor_sha(value):
    """값·형태·dtype를 포함해 재사용한 CPU 입력의 동일성을 기록한다."""
    value = value.detach().cpu().contiguous()
    prefix = str((tuple(value.shape), str(value.dtype))).encode()
    return hashlib.sha256(prefix + value.numpy().tobytes()).hexdigest()


def difference(actual, expected, atol, rtol):
    actual, expected = actual.detach().cpu().double(), expected.detach().cpu().double()
    error = (actual - expected).abs()
    scale = expected.abs().max().item()
    a, b = actual.reshape(-1), expected.reshape(-1)
    denominator = torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)
    return {
        'max_abs_error': error.max().item(),
        'rms_error': torch.sqrt((error * error).mean()).item(),
        'reference_max_abs': scale,
        'max_abs_error_over_reference_max': error.max().item() / scale if scale else None,
        'cosine': (torch.dot(a, b) / denominator).item() if denominator else None,
        'finite': bool(torch.isfinite(actual).all()),
        'passed': bool(torch.allclose(actual, expected, atol=atol, rtol=rtol)),
    }


def sequential(dimensions):
    layers = []
    for index, (left, right) in enumerate(zip(dimensions, dimensions[1:])):
        layers.append(nn.Linear(left, right))
        if index < len(dimensions) - 2:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


def fixtures(seed):
    """모든 CPU 데이터를 XLA 초기화 전에 고정한다. CPU 난수만 사용한다."""
    torch.manual_seed(seed)
    exact = nn.Linear(2, 2)
    with torch.no_grad():
        exact.weight.copy_(torch.tensor([[.5, -.25], [-1., 2.]]))
        exact.bias.copy_(torch.tensor([.25, -.5]))
    cases = [{
        'name': 'exact_binary_linear_2_2', 'module': exact,
        'inputs': torch.tensor([[1., 2.], [-1., .5], [0., -2.]]),
        'upstream': torch.tensor([[.5, -1.], [2., .25], [-.5, .5]]),
    }]
    for batch, left, right in [(2, 52, 128), (32, 52, 128), (32, 128, 128)]:
        cases.append({'name': f'linear_b{batch}_{left}_{right}',
                      'module': nn.Linear(left, right),
                      'inputs': torch.randn(batch, left),
                      'upstream': torch.randn(batch, right)})
    cases.append({'name': 'elu_b32_128', 'module': nn.ELU(),
                  'inputs': torch.randn(32, 128), 'upstream': torch.randn(32, 128)})
    for name, dimensions in [('actor', [52, 128, 128, 9]),
                             ('critic', [104, 128, 128, 1])]:
        cases.append({'name': f'{name}_stock_mlp_b32', 'module': sequential(dimensions),
                      'inputs': torch.randn(32, dimensions[0]),
                      'upstream': torch.randn(32, dimensions[-1])})
    return cases


def fallback_counters(metrics):
    return {name: metrics.counter_value(name) for name in metrics.counter_names()
            if name.startswith('aten::')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device-id', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--compile-mode', choices=['default', 'hifi4'], default='default')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    cases = fixtures(args.seed)
    fixture_path = args.output / 'fixtures.pt'
    torch.save([{key: value.state_dict() if key == 'module' else value
                 for key, value in case.items()} for case in cases], fixture_path)
    os.environ['TT_VISIBLE_DEVICES'] = str(args.device_id)
    os.environ['PJRT_DEVICE'] = 'TT'
    os.environ['XLA_STABLEHLO_COMPILE'] = '1'
    import torch_xla
    import torch_xla.debug.metrics as metrics
    compile_options = {}
    if args.compile_mode == 'hifi4':
        compile_options = {'optimization_level': '0', 'math_fidelity': 'hifi4',
                           'fp32_dest_acc_en': 'true'}
        torch_xla.set_custom_compile_options(compile_options)
    # CPU에서 첫 backward를 호출하기 전에 XLA의 autograd 실행 큐를 초기화한다.
    device = torch_xla.device()
    baseline_fallbacks = fallback_counters(metrics)
    report = {
        'started_at': datetime.now(timezone.utc).isoformat(),
        'python': sys.executable, 'torch_version': torch.__version__,
        'torch_xla_version': torch_xla.__version__,
        'pjrt_plugin_tt_version': importlib.metadata.version('pjrt-plugin-tt'),
        'device_id': args.device_id, 'xla_device': str(device), 'seed': args.seed,
        'compile_mode': args.compile_mode, 'compile_options': compile_options,
        'matmul_precision': torch.get_float32_matmul_precision(),
        'fixture_sha256': hashlib.sha256(fixture_path.read_bytes()).hexdigest(),
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'comparison_tolerances': {'forward': {'atol': 1e-4, 'rtol': 1e-4},
                                 'backward': {'atol': 3e-4, 'rtol': 3e-4}},
        'cases': [], 'complete': False,
        'scope': '기본 PyTorch 연산의 합성 입력 검사. 하드웨어/컴파일러 원인 판정 및 논문 성능 검증은 아님.',
    }
    (args.output / 'source.py.txt').write_text(Path(__file__).read_text())

    def save():
        path = args.output / 'result.json'
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        temporary.replace(path)

    save()
    for case in cases:
        start = time.perf_counter()
        row = {'name': case['name'], 'status': 'running',
               'input_sha256': tensor_sha(case['inputs']),
               'upstream_sha256': tensor_sha(case['upstream']),
               'parameter_sha256': {name: tensor_sha(p) for name, p in case['module'].named_parameters()}}
        report['cases'].append(row)
        save()
        print(json.dumps({'phase': 'start', 'case': row['name']}, ensure_ascii=False), flush=True)
        try:
            cpu = copy.deepcopy(case['module'])
            cpu_x = case['inputs'].clone().requires_grad_(True)
            cpu_y = cpu(cpu_x)
            cpu_y.backward(case['upstream'])
            gold = copy.deepcopy(case['module']).double()
            gold_x = case['inputs'].double().requires_grad_(True)
            gold_y = gold(gold_x)
            gold_y.backward(case['upstream'].double())

            model = copy.deepcopy(case['module']).to(device)
            x = case['inputs'].to(device).detach().requires_grad_(True)
            upstream = case['upstream'].to(device)
            # 계산 전에 전송 오차나 다른 파라미터를 사용한 가능성을 제외한다.
            row['input_transfer_exact'] = torch.equal(x.detach().cpu(), case['inputs'])
            row['upstream_transfer_exact'] = torch.equal(upstream.cpu(), case['upstream'])
            row['parameter_transfer_exact'] = all(torch.equal(p.detach().cpu(), cpu.get_parameter(name).detach())
                                                   for name, p in model.named_parameters())
            assert row['input_transfer_exact'] and row['upstream_transfer_exact'] and row['parameter_transfer_exact']
            y = model(x)
            torch_xla.sync(wait=True)
            actual_y = y.detach().cpu().clone()
            row['forward_vs_cpu'] = difference(actual_y, cpu_y, 1e-4, 1e-4)
            row['forward_vs_float64'] = difference(actual_y, gold_y, 1e-4, 1e-4)
            row['cpu_forward_vs_float64'] = difference(cpu_y, gold_y, 1e-4, 1e-4)
            save()
            # 동일한 출력 기울기를 넣어 loss.sum()/mean()의 합산 미분을 제외한다.
            y.backward(upstream)
            torch_xla.sync(wait=True)
            gradients = {'input': x.grad.detach().cpu().clone()}
            gradients.update({name: p.grad.detach().cpu().clone() for name, p in model.named_parameters()})
            expected = {'input': cpu_x.grad}
            expected.update({name: p.grad for name, p in cpu.named_parameters()})
            gold_gradients = {'input': gold_x.grad}
            gold_gradients.update({name: p.grad for name, p in gold.named_parameters()})
            row['backward_vs_cpu'] = {name: difference(g, expected[name], 3e-4, 3e-4)
                                      for name, g in gradients.items()}
            row['backward_vs_float64'] = {name: difference(g, gold_gradients[name], 3e-4, 3e-4)
                                          for name, g in gradients.items()}
            row['cpu_backward_vs_float64'] = {name: difference(g, gold_gradients[name], 3e-4, 3e-4)
                                              for name, g in expected.items()}
            row['learning_tensor_devices'] = {'input': str(x.device), 'input_gradient': str(x.grad.device),
                'parameters': {name: str(p.device) for name, p in model.named_parameters()},
                'gradients': {name: str(p.grad.device) for name, p in model.named_parameters()}}
            counters = fallback_counters(metrics)
            row['cpu_fallback_counter_delta'] = {name: value - baseline_fallbacks.get(name, 0)
                                                   for name, value in counters.items()
                                                   if value != baseline_fallbacks.get(name, 0)}
            row['passed'] = row['forward_vs_cpu']['passed'] and all(g['passed'] for g in row['backward_vs_cpu'].values()) and not row['cpu_fallback_counter_delta']
            row['status'] = 'completed'
            torch.save({'cpu_output': cpu_y.detach(), 'xla_output': actual_y,
                        'float64_output': gold_y.detach(), 'cpu_gradients': expected,
                        'xla_gradients': gradients, 'float64_gradients': gold_gradients},
                       args.output / (case['name'] + '.pt'))
        except Exception:
            row['status'] = 'error'
            row['passed'] = False
            row['error'] = traceback.format_exc()
        row['wall_seconds'] = time.perf_counter() - start
        save()
        print(json.dumps({'phase': 'done', 'case': row['name'], 'status': row['status'],
                          'passed': row['passed'], 'forward': row.get('forward_vs_cpu'),
                          'gradient_max_abs': max((g['max_abs_error'] for g in row.get('backward_vs_cpu', {}).values()), default=None)},
                         ensure_ascii=False), flush=True)
    report['complete'] = True
    report['passed'] = all(row['passed'] for row in report['cases'])
    report['finished_at'] = datetime.now(timezone.utc).isoformat()
    report['port_backend_imported'] = 'decplm_mujoco.backend' in sys.modules
    report['port_npu_math_imported'] = 'decplm_mujoco.npu_math' in sys.modules
    assert not report['port_backend_imported'] and not report['port_npu_math_imported']
    save()
    (args.output / 'xla_metrics.txt').write_text(metrics.metrics_report())
    return 0 if report['passed'] else 2


if __name__ == '__main__':
    sys.exit(main())
