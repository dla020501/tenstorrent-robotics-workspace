"""Bounded BF16 SiLU forward/VJP qualification against PyTorch and stock TTML."""
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES'] = '5'
os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'

import torch
import ttnn
import ttml

from tenstorrent.native_program import NativeProgram
from tenstorrent.ttml_ops import PreciseSiLU
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261104)
    output = Path('outputs/tenstorrent/bf16_silu_device/generalized_adapter')
    output.mkdir(exist_ok=True)
    report = {'passed': False, 'pid': os.getpid(), 'restricted_pci_device': 5,
              'thresholds': {'forward_atol': 1e-3, 'forward_rtol': 1/128,
                             'backward_atol': 1e-3, 'backward_rtol': 1/128, 'gradient_nrmse': 1e-3},
              'cases': []}
    (output / 'result.json').write_text(json.dumps(report, indent=2))
    cases = []
    for width in [1024, 2048, 2816, 4096]:
        x = torch.randn(32, width).to(torch.bfloat16).requires_grad_()
        x.data[0, :8] = torch.tensor([-80, -10, -2, -1.28, 0, 2, 10, 80]).to(torch.bfloat16)
        dy = torch.randn_like(x)
        expected = torch.nn.functional.silu(x)
        reference, = torch.autograd.grad(expected, x, dy)
        programs = [NativeProgram(Path('outputs/tenstorrent/fusion_compile') / f'{name}_32_{width}.json')
                    for name in ['bf16_silu_forward', 'bf16_silu_backward']]
        cases.append((x.detach(), dy, expected.detach(), reference, programs))
    assert not device_handles(), device_handles()
    context = ttml.autograd.AutoContext.get_instance()
    start = time.monotonic()
    context.open_device([1, 1], [0])
    try:
        report['opened_device_files'] = device_handles()
        assert report['opened_device_files'] == [5]
        for x, dy, expected, reference, programs in cases:
            values = [ttnn.from_torch(value, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                      device=context.get_device()) for value in [x, dy, torch.zeros_like(x), torch.zeros_like(x)]]
            programs[0](values[0], values[2])
            programs[1](values[0], values[1], values[3])
            actual = ttnn.to_torch(values[2])
            gradient = ttnn.to_torch(values[3])
            leaf = ttml.autograd.create_tensor(ttnn.reshape(values[0], (1, 1, 32, x.shape[1])), True)
            baseline = ttml.ops.unary.silu(leaf)
            baseline.set_grad(ttnn.reshape(values[1], (1, 1, 32, x.shape[1])))
            baseline.backward(False)
            old_gradient = ttnn.to_torch(leaf.get_grad()).reshape_as(reference)
            wrapped_leaf = ttml.autograd.create_tensor(ttnn.slice(ttnn.reshape(values[0],(1,1,32,x.shape[1])),
                (0,0,0,0),(1,1,24,x.shape[1])),True)
            wrapped = PreciseSiLU.apply(wrapped_leaf,{x.shape[1]:tuple(programs)})
            wrapped.set_grad(ttnn.slice(ttnn.reshape(values[1],(1,1,32,x.shape[1])),
                (0,0,0,0),(1,1,24,x.shape[1])))
            wrapped.backward(False)
            wrapped_output = torch.from_numpy(wrapped.to_numpy(ttnn.float32)).reshape(24,-1)
            wrapped_gradient = ttnn.to_torch(wrapped_leaf.get_grad()).reshape(24,-1).float()
            record = {'width': x.shape[1],
                'forward_max_abs': (actual.float() - expected.float()).abs().max().item(),
                'gradient_nrmse': ((gradient.float() - reference.float()).norm() / reference.float().norm()).item(),
                'stock_gradient_nrmse': ((old_gradient.float() - reference.float()).norm() / reference.float().norm()).item()}
            record['adapter_24_row_forward_exact'] = torch.equal(wrapped_output,actual[:24].float())
            record['adapter_24_row_gradient_exact'] = torch.equal(wrapped_gradient,gradient[:24].float())
            report['cases'].append(record)
            torch.save({'x': x, 'dy': dy, 'expected': expected, 'actual': actual,
                        'expected_gradient': reference, 'actual_gradient': gradient, 'stock_gradient': old_gradient},
                       output / f'evidence_32_{x.shape[1]}.pt')
            (output / 'result.json').write_text(json.dumps(report, indent=2))
            torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1/128)
            torch.testing.assert_close(gradient, reference, atol=1e-3, rtol=1/128)
            assert record['gradient_nrmse'] <= 1e-3, record
            assert record['gradient_nrmse'] < record['stock_gradient_nrmse'], record
            assert record['adapter_24_row_forward_exact'] and record['adapter_24_row_gradient_exact']
            context.reset_graph()
        report['passed'] = True
    finally:
        context.reset_graph()
        ttml.close_device_mesh()
        report['device_session_seconds'] = time.monotonic() - start
        (output / 'result.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
