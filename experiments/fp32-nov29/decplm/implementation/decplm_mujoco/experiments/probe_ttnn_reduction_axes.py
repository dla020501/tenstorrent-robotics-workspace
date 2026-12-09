"""TTNN의 같은 입력을 여러 축 합산과 한 축 합산으로 나눠 정밀도를 대조한다."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ['TT_VISIBLE_DEVICES'] = '5'
    from pjrt_plugin_tt import setup_tt_metal_home
    setup_tt_metal_home()
    import ttnn
    from .verify_nn_adam_npu import compare
    # 물리 5번만 보이도록 제한했으므로 TTNN의 논리 장치 번호는 0이다.
    device = ttnn.open_device(device_id=0)
    report = dict(complete=False, cases=[], device_id=5,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.output/'source.py.txt').write_bytes(Path(__file__).read_bytes())
    config = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4,
                                             math_approx_mode=False, fp32_dest_acc_en=True)
    try:
        initial = torch.linspace(-2., 2., 32).reshape(1, 2, 4, 4)
        for name, module in [('ELU', torch.nn.ELU()), ('CELU', torch.nn.CELU(.2)),
                             ('SELU', torch.nn.SELU()), ('AvgPool2d', torch.nn.AvgPool2d(2))]:
            values = (module(initial)-.37).square()
            multi = ttnn.from_torch(values, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
            flat = ttnn.from_torch(values.reshape(1, 1, 1, -1), dtype=ttnn.float32,
                                   layout=ttnn.TILE_LAYOUT, device=device)
            # dtype와 누산 설정은 같게 유지하고 축의 분해 경로만 바꾼다.
            multi_result = ttnn.to_torch(ttnn.sum(multi, dim=(0, 1, 2, 3), compute_kernel_config=config)).reshape(())
            flat_result = ttnn.to_torch(ttnn.sum(flat, dim=3, compute_kernel_config=config)).reshape(())
            row = dict(name=name, multi_axis=compare(values.sum(), multi_result),
                       single_axis=compare(values.sum(), flat_result))
            report['cases'].append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
        report['complete'] = True
    finally:
        ttnn.close_device(device)
        (args.output/'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
