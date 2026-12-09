"""기본 SELU의 기울기 누락과 프로세스 한정 우회 경로를 실제 NPU에서 비교한다.

설치된 PyTorch/TT-XLA 파일은 수정하지 않는다. 기본 nn.SELU, 기본 연산을
조합한 산식, 임시 AutogradXLA 등록을 구분한다. 임시 등록은 검사 뒤 해제한다.
사용자 정의 backward는 작성하지 않으며 미분은 기본 PyTorch 연산에 맡긴다.
"""
import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import traceback
import warnings

import torch


def selu_from_torch_ops(value):
    """양수의 exp 오버플로와 0에서의 미분 선택까지 고려한 SELU 산식."""
    alpha = 1.6732632423543772
    scale = 1.0507009873554805
    positive = value > 0
    # 선택하지 않는 음수 분기에 양수100 등을 넣어 exp가 발산하는 일을 피한다.
    negative_input = torch.where(positive, torch.zeros_like(value), value)
    negative = (scale * alpha) * torch.expm1(negative_input)
    return torch.where(positive, scale * value, negative)


def metrics(actual, expected):
    delta = (actual.double() - expected.double()).abs()
    return {'max_abs_error': float(delta.max()),
            'finite': bool(torch.isfinite(actual).all()),
            'passed': bool(torch.allclose(actual, expected, atol=3e-4, rtol=3e-4))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device-id', type=int, default=5)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ['TT_VISIBLE_DEVICES'] = str(args.device_id)
    os.environ['PJRT_DEVICE'] = 'TT'
    os.environ['XLA_STABLEHLO_COMPILE'] = '1'
    import torch_xla
    import torch_xla.debug.metrics as xla_metrics
    torch.set_num_threads(1)
    # CPU의 첫 backward보다 먼저 XLA 장치를 초기화한다.
    device = torch_xla.device()
    torch.manual_seed(42)
    inputs = [
        ('fixed_points', torch.tensor([[-3., -1., -.1, 0., .1, 1., 3.]])),
        ('random_32_128', torch.randn(32, 128)),
        ('large_magnitudes', torch.tensor([[-100., -20., -3., 0., 3., 20., 100.]])),
    ]
    fixtures = [(name, x, torch.randn_like(x) if name.startswith('random') else torch.ones_like(x))
                for name, x in inputs]
    torch.save(fixtures, args.output / 'fixtures.pt')
    report = {'torch': torch.__version__, 'torch_xla': torch_xla.__version__,
              'pjrt_plugin_tt': metadata.version('pjrt-plugin-tt'), 'device_id': args.device_id,
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'cases': [], 'complete': False,
              'scope': '기본 SELU와 프로세스 한정 우회 비교. 설치 라이브러리의 공식 수정이나 전체 nn 지원 검증은 아님.'}
    (args.output / 'source.py.txt').write_text(Path(__file__).read_text())
    (args.output / 'dispatch_before.txt').write_text(torch._C._dispatch_dump_table('aten::selu'))
    report['native_has_autograd_xla_kernel'] = torch._C._dispatch_has_kernel_for_dispatch_key('aten::selu', 'AutogradXLA')
    baseline = {n: xla_metrics.counter_value(n) for n in xla_metrics.counter_names() if n.startswith('aten::')}

    def save():
        (args.output / 'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')

    def run(mode, operation):
        for name, values, upstream in fixtures:
            row = {'mode': mode, 'fixture': name}
            try:
                # CPU 기준도 같은 입력과 출력 기울기를 사용한다.
                cpu_x = values.clone().requires_grad_(True)
                cpu_y = torch.nn.SELU()(cpu_x)
                cpu_y.backward(upstream)
                x = values.to(device).detach().requires_grad_(True)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    y = operation(x)
                    torch_xla.sync(wait=True)
                    # 손실 합산을 추가하지 않고 고정된 출력 기울기를 직접 넣는다.
                    y.backward(upstream.to(device))
                    torch_xla.sync(wait=True)
                row['warnings'] = [str(w.message) for w in caught]
                row['input_is_leaf'] = x.is_leaf
                row['output_grad_fn'] = type(y.grad_fn).__name__ if y.grad_fn else None
                actual_y = y.detach().cpu()
                actual_g = x.grad.detach().cpu() if x.grad is not None else None
                row['forward'] = metrics(actual_y, cpu_y.detach())
                row['gradient_missing'] = actual_g is None
                row['gradient'] = metrics(actual_g, cpu_x.grad) if actual_g is not None else None
                row['gradient_device'] = str(x.grad.device) if x.grad is not None else None
                if name != 'random_32_128':
                    row.update(input=values.tolist(), upstream=upstream.tolist(),
                               cpu_output=cpu_y.detach().tolist(), npu_output=actual_y.tolist(),
                               cpu_gradient=cpu_x.grad.tolist(),
                               npu_gradient=actual_g.tolist() if actual_g is not None else None)
                torch.save({'cpu_output': cpu_y.detach(), 'npu_output': actual_y,
                            'cpu_gradient': cpu_x.grad, 'npu_gradient': actual_g},
                           args.output / (mode + '-' + name + '.pt'))
            except Exception:
                row['error'] = traceback.format_exc()
            report['cases'].append(row)
            save()
            print(json.dumps({'mode': mode, 'fixture': name, 'missing': row.get('gradient_missing'),
                              'gradient': row.get('gradient'), 'error': row.get('error')}, ensure_ascii=False), flush=True)

    run('native_nn_selu', torch.nn.SELU())
    run('composed_torch_ops', selu_from_torch_ops)
    library = None
    try:
        # 등록은 이 프로세스의 XLA autograd 경로에만 적용된다. 디스크 수정은 없다.
        # 설치된 Library에는 with 문 인터페이스가 없어 생성/해제를 직접 짝짓는다.
        library = torch.library.Library('aten', 'IMPL', 'AutogradXLA')
        library.impl('selu', selu_from_torch_ops)
        report['temporary_has_autograd_xla_kernel'] = torch._C._dispatch_has_kernel_for_dispatch_key('aten::selu', 'AutogradXLA')
        run('temporary_dispatch_nn_selu', torch.nn.SELU())
    except Exception:
        report['temporary_registration_error'] = traceback.format_exc()
    finally:
        if library is not None:
            library._destroy()
    # 임시 등록이 사라진 뒤에도 기본 동작을 다시 확인한다.
    report['restored_has_autograd_xla_kernel'] = torch._C._dispatch_has_kernel_for_dispatch_key('aten::selu', 'AutogradXLA')
    run('native_after_restore', torch.nn.SELU())
    report['cpu_fallback_counter_delta'] = {n: xla_metrics.counter_value(n) - baseline.get(n, 0)
        for n in xla_metrics.counter_names() if n.startswith('aten::') and xla_metrics.counter_value(n) != baseline.get(n, 0)}
    report['complete'] = True
    save()


if __name__ == '__main__':
    main()
