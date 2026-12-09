"""손실 원소와 합산을 분리해 NPU 손실값 차이가 생기는 단계를 확인한다."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.update(TT_VISIBLE_DEVICES='5', PJRT_DEVICE='TT', XLA_STABLEHLO_COMPILE='1')
    import torch_xla
    import torch_xla.debug.metrics as metrics
    from decplm_mujoco.tt_xla_nn_fixes import load
    from .verify_nn_adam_npu import compare
    device = torch_xla.device()
    load(build=False)
    initial = torch.linspace(-2., 2., 32).reshape(1, 2, 4, 4)
    before = {n: metrics.counter_value(n) for n in metrics.counter_names() if n.startswith('aten::')}
    report = dict(complete=False, device_id=5, cases=[],
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.output/'source.py.txt').write_bytes(Path(__file__).read_bytes())
    for name, module in [('ELU', torch.nn.ELU()), ('CELU', torch.nn.CELU(.2)),
                         ('SELU', torch.nn.SELU()), ('AvgPool2d', torch.nn.AvgPool2d(2))]:
        cpu_terms = (module(initial) - .37).square()
        terms = (module(initial.to(device)) - .37).square()
        mean, total = terms.mean(), terms.sum()
        # 실행 그래프도 보관한다. 관측용 CPU 복사는 모든 NPU 연산 구성 후 수행한다.
        (args.output/(name+'.hlo.txt')).write_text(torch_xla._XLAC._get_xla_tensors_hlo([mean, total]))
        torch_xla.sync(wait=True)
        npu_terms, npu_mean, npu_total = terms.cpu(), mean.cpu(), total.cpu()
        row = dict(name=name, elementwise=compare(cpu_terms, npu_terms),
                   mean=compare(cpu_terms.mean(), npu_mean), sum=compare(cpu_terms.sum(), npu_total),
                   mean_same_terms=compare(npu_terms.mean(), npu_mean),
                   sum_same_terms=compare(npu_terms.sum(), npu_total))
        torch.save(dict(cpu_terms=cpu_terms, npu_terms=npu_terms,
                        npu_mean=npu_mean, npu_sum=npu_total), args.output/(name+'.pt'))
        report['cases'].append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    report.update(complete=True, cpu_fallback_delta={n: metrics.counter_value(n)-before.get(n, 0)
        for n in metrics.counter_names() if n.startswith('aten::') and metrics.counter_value(n) != before.get(n, 0)})
    (args.output/'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
