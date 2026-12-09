"""One short native normalization fixture on PCI NPU 5, before full FM use."""
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES'] = '5'
os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'

import torch
import ttnn

from tenstorrent.native_program import NativeProgram
from tenstorrent.verify_fusion_device import device_handles
from models.rdt.norm import RMSNorm


def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261103)
    output = Path('outputs/tenstorrent/bf16_rms_device')
    output.mkdir(parents=True, exist_ok=True)
    report = {'passed': False, 'pid': os.getpid(), 'restricted_pci_device': 5,
              'input_output_dtype': 'bfloat16', 'internal_dtype': 'float32', 'cases': []}
    (output / 'result.json').write_text(json.dumps(report, indent=2))
    cases = []
    for rows, width in [(32, 1024), (256, 128), (128, 128)]:
        x = torch.randn(rows, width, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn_like(x)
        expected = RMSNorm(width, eps=1e-5).to(torch.bfloat16)(x)
        gradient, = torch.autograd.grad(expected, x, dy)
        programs = [NativeProgram(Path('outputs/tenstorrent/fusion_compile') / f'{name}_{rows}_{width}.json')
                    for name in ['bf16_rms_forward', 'bf16_rms_backward']]
        cases.append((x.detach(), dy, expected.detach(), gradient, programs))
    assert not device_handles(), device_handles()
    start = time.monotonic()
    device = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), physical_device_ids=[0])
    try:
        report['opened_device_files'] = device_handles()
        assert report['opened_device_files'] == [5]
        for x, dy, expected, gradient, programs in cases:
            tensors = [ttnn.from_torch(value, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
                       for value in [x, dy, torch.zeros_like(x), torch.zeros_like(x)]]
            programs[0](tensors[0], tensors[2])
            actual = ttnn.to_torch(tensors[2])
            record = {'shape': list(x.shape), 'forward_max_abs': (actual.float() - expected.float()).abs().max().item()}
            report['cases'].append(record)
            torch.save({'x': x, 'dy': dy, 'actual': actual, 'expected': expected}, output / f'evidence_{x.shape[0]}_{x.shape[1]}.pt')
            torch.testing.assert_close(actual, expected, atol=1/128, rtol=1/128)
            programs[1](tensors[0], tensors[1], tensors[3])
            observed_grad = ttnn.to_torch(tensors[3])
            record['gradient_nrmse'] = ((observed_grad.float() - gradient.float()).norm() / gradient.float().norm()).item()
            torch.save({'x': x, 'dy': dy, 'actual': actual, 'expected': expected,
                        'actual_gradient': observed_grad, 'expected_gradient': gradient},
                       output / f'evidence_{x.shape[0]}_{x.shape[1]}.pt')
            torch.testing.assert_close(observed_grad, gradient, atol=1/128, rtol=1/128)
            assert record['gradient_nrmse'] <= 1e-3, record
        report['passed'] = True
    finally:
        ttnn.close_mesh_device(device)
        report['device_session_seconds'] = time.monotonic() - start
        (output / 'result.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
