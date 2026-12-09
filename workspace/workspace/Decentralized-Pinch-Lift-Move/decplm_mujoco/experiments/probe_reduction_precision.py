"""동일 입력으로 기본 합산과 FP32 컴파일 옵션의 효과를 분리해서 확인한다."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--mode', choices=['default', 'fp32'], required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.update(PJRT_DEVICE='TT', TT_VISIBLE_DEVICES='5', XLA_STABLEHLO_COMPILE='1')
    import torch_xla
    from decplm_mujoco.tt_xla_nn_fixes import load
    from .verify_nn_adam_npu import compare
    options = dict(export_path=str((args.output/'ir').resolve()))
    if args.mode == 'fp32':
        options.update(fp32_dest_acc_en=True, math_fidelity='hifi4', math_approx_mode=False)
    torch_xla.set_custom_compile_options(options)
    device = torch_xla.device()
    load(build=False)
    initial = torch.linspace(-2., 2., 32).reshape(1, 2, 4, 4)
    report = dict(mode=args.mode, options=options, cases=[], complete=False,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.output/'source.py.txt').write_bytes(Path(__file__).read_bytes())
    for name, module in [('ELU', torch.nn.ELU()), ('CELU', torch.nn.CELU(.2)),
                         ('SELU', torch.nn.SELU()), ('AvgPool2d', torch.nn.AvgPool2d(2))]:
        # 모듈 출력 차이를 배제하려고 합산할 원소를 먼저 CPU에서 고정한다.
        values = (module(initial)-.37).square()
        x = values.to(device)
        mean, total = x.mean(), x.sum()
        torch_xla.sync(wait=True)
        row = dict(name=name, transfer_exact=torch.equal(values, x.cpu()),
                   mean=compare(values.mean(), mean.cpu()), sum=compare(values.sum(), total.cpu()))
        report['cases'].append(row)
        torch.save(dict(values=values, npu_mean=mean.cpu(), npu_sum=total.cpu()), args.output/(name+'.pt'))
        print(json.dumps(row, ensure_ascii=False), flush=True)
    report['complete'] = True
    (args.output/'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
