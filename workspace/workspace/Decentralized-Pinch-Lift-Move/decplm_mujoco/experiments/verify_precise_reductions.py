"""FP32 합산 수정의 축·홀수 길이·배치·역전파를 실제 NPU에서 검사한다."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import traceback
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.update(TT_VISIBLE_DEVICES='5', PJRT_DEVICE='TT', XLA_STABLEHLO_COMPILE='1')
    import torch_xla
    import torch_xla.debug.metrics as metrics
    from decplm_mujoco.tt_xla_nn_fixes import load, SOURCE
    from .verify_nn_adam_npu import compare
    device = torch_xla.device()
    library = load(build=False)
    torch.manual_seed(20261020)
    fixtures = [(f'length_{n}', torch.randn(n), None, False) for n in [1, 3, 31, 32, 33, 257, 1024, 4096]]
    for dims in [None, (), (0,), (1,), (-1,), (0, 2), (2, 0)]:
        for keep in [True, False]:
            fixtures.append((f'axes_{dims}_keep_{keep}', torch.randn(3, 5, 7), dims, keep))
    fixtures += [('scalar', torch.tensor(1.25), None, False),
                 ('zeros', torch.zeros(3, 5), (1,), True),
                 ('integer_exact', torch.arange(35, dtype=torch.float32).reshape(5, 7), (0,), False)]
    rows = []
    report = dict(complete=False, cases=rows, device_id=5,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  cpp_source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                  library_sha256=hashlib.sha256(Path(library).read_bytes()).hexdigest())
    (args.output/'source.py.txt').write_bytes(Path(__file__).read_bytes())
    torch.save(fixtures, args.output/'fixtures.pt')
    for name, values, dims, keep in fixtures:
        for op in ['sum', 'mean']:
            row = dict(name=name, op=op, dimensions=dims, keepdim=keep)
            before = {n: metrics.counter_value(n) for n in metrics.counter_names() if n.startswith('aten::')}
            try:
                cpu = values.clone().requires_grad_(True)
                npu = values.to(device).requires_grad_(True)
                options = dict(dim=dims, keepdim=keep)
                expected = getattr(cpu, op)(**options)
                actual = getattr(npu, op)(**options)
                upstream = torch.randn_like(expected)
                expected.backward(upstream)
                actual.backward(upstream.to(device))
                torch_xla.sync(wait=True)
                row.update(forward=compare(expected.detach(), actual.detach().cpu()),
                           gradient=compare(cpu.grad, npu.grad.cpu()), gradient_device=str(npu.grad.device))
                # CPU와 NPU의 덧셈 순서 차이와 실제 오차를 구분하도록 FP64 기준도 보관한다.
                reference = getattr(values.double(), op)(**options)
                row['fp64_reference'] = compare(reference, actual.detach().cpu().double())
                torch.save(dict(input=values, upstream=upstream, cpu=expected.detach(),
                                npu=actual.detach().cpu(), fp64=reference,
                                cpu_gradient=cpu.grad, npu_gradient=npu.grad.cpu()),
                           args.output/(name+'_'+op+'.pt'))
            except Exception:
                row['error'] = traceback.format_exc()
            row['cpu_fallback_delta'] = {n: metrics.counter_value(n)-before.get(n, 0)
                for n in metrics.counter_names() if n.startswith('aten::') and metrics.counter_value(n) != before.get(n, 0)}
            row['passed'] = all(row.get(k, {}).get('passed', False) for k in ['forward', 'gradient', 'fp64_reference']) and not row['cpu_fallback_delta']
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            (args.output/'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    report.update(complete=True, passed=all(r['passed'] for r in rows))
    (args.output/'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    (args.output/'metrics.txt').write_text(metrics.metrics_report())


if __name__ == '__main__':
    main()
