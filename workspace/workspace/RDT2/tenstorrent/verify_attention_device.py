"""One-device FP32-intermediate GQA checks, including padding/all-masked rows."""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES'] = '5'
os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'

import torch
import ttnn
import ttml
from torch.nn.attention import SDPBackend, sdpa_kernel

from tenstorrent.native_program import NativeProgram
from tenstorrent.ttml_attention import PreciseAttention
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261104)
    output = Path('outputs/tenstorrent/attention_device/direct_sfpu')
    output.mkdir(exist_ok=True)
    report = {'passed': False, 'pid': os.getpid(), 'restricted_pci_device': 5,
              'source_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in [Path('tenstorrent/ttml_attention.py'), Path('tenstorrent/sfpu_linear.py'),
                             *sorted(Path('tenstorrent/kernels').glob('sfpu_linear_*.cpp'))]},
              'thresholds': {'nrmse': 0.003, 'atol': 1e-3, 'rtol': 1/128}, 'cases': []}
    (output / 'result.json').write_text(json.dumps(report, indent=2))
    programs = {name: {length: NativeProgram(Path('outputs/tenstorrent/fusion_compile') /
                (f'fp32_softmax_{name}.json' if length == 32 else f'fp32_softmax_{name}_256_{length}.json'))
                for length in [32, 416]}
                for name in ['forward', 'backward']}
    programs['row_dot'] = {(rows, width): NativeProgram(Path('outputs/tenstorrent/fusion_compile') / f'fp32_row_dot_{rows}_{width}.json')
                            for rows, width in [(8192, 128), (32768, 32), (106496, 128), (32768, 416), (425984, 32)]}
    cases = []
    for length, valid_keys in [(32, 28), (32, 12), (32, 0), (416, 404)]:
        q = torch.randn(1, 8, 32, 128, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(1, 4, length, 128, dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn_like(k, requires_grad=True)
        mask = (torch.arange(length) < valid_keys).reshape(1, 1, 1, length).expand(1, 1, 32, length)
        flash = torch.nn.functional.scaled_dot_product_attention(
            q, k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1), attn_mask=mask)
        with sdpa_kernel(SDPBackend.MATH):
            expected = torch.nn.functional.scaled_dot_product_attention(
                q, k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1), attn_mask=mask)
        seed = torch.randn_like(expected)
        gradients = torch.autograd.grad(expected, (q, k, v), seed)
        flash_gradients = torch.autograd.grad(flash, (q, k, v), seed)
        cases.append(([q.detach(), k.detach(), v.detach()], mask, expected.detach(), seed, gradients,
                      flash.detach(), flash_gradients))
    report['reference'] = 'PyTorch SDPA Math, FP32 attention intermediates and BF16 boundaries'
    assert not device_handles(), device_handles()
    context = ttml.autograd.AutoContext.get_instance()
    start = time.monotonic()
    context.open_device([1, 1], [0])
    try:
        report['opened_device_files'] = device_handles()
        assert report['opened_device_files'] == [5]
        for values, mask, expected, seed, gradients, flash, flash_gradients in cases:
            inputs = [ttml.autograd.Tensor.from_numpy(x.float().numpy(), ttnn.TILE_LAYOUT, ttnn.bfloat16) for x in values]
            for tensor in inputs:
                tensor.set_requires_grad(True)
            native_mask = ttml.autograd.Tensor.from_numpy(mask.float().contiguous().numpy(), ttnn.TILE_LAYOUT, ttnn.bfloat16)
            trace = {}
            actual = PreciseAttention.apply(*inputs, native_mask, programs, trace)
            actual.set_grad(ttnn.from_torch(seed, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=context.get_device()))
            actual.backward(False)
            observed = torch.from_numpy(actual.to_numpy(ttnn.float32))
            native_gradients = [ttnn.to_torch(x.get_grad()).float() for x in inputs]
            record = {'valid_keys': int(mask[0, 0, 0].sum()), 'errors': {}}
            record['cpu_flash_errors'] = {}
            record['cpu_flash_gate_passed'] = True
            for name, a, b in zip(['forward', 'query', 'key', 'value'], [observed, *native_gradients], [flash, *flash_gradients]):
                delta = (a.float() - b.float()).abs()
                nrmse = ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()
                record['cpu_flash_errors'][name] = nrmse
                record['cpu_flash_gate_passed'] &= bool(torch.all(delta <= 1e-3 + b.float().abs() / 128)) and nrmse <= 0.003
            report['cases'].append(record)
            torch.save({'inputs': values, 'mask': mask, 'seed': seed, 'expected': expected,
                        'actual': observed, 'expected_gradients': gradients, 'actual_gradients': native_gradients,
                        'trace': {name: ttnn.to_torch(value).float() for name, value in trace.items()}},
                       output / f'evidence_{record["valid_keys"]}.pt')
            for name, a, b in zip(['forward', 'query', 'key', 'value'], [observed, *native_gradients], [expected, *gradients]):
                error = ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()
                record['errors'][name] = error
            record['gates'] = {}
            for name, a, b in zip(['forward', 'query', 'key', 'value'], [observed, *native_gradients], [expected, *gradients]):
                close = torch.all((a.float() - b.float()).abs() <= 1e-3 + b.float().abs() / 128)
                record['gates'][name] = bool(close) and record['errors'][name] <= 0.003
            (output / 'result.json').write_text(json.dumps(report, indent=2))
            assert all(torch.isfinite(x).all() for x in [observed, *native_gradients])
            context.reset_graph()
        report['passed'] = all(all(case['gates'].values()) for case in report['cases'])
        report['frozen_kv_forward_query_passed'] = all(case['gates']['forward'] and case['gates']['query']
                                                     for case in report['cases'])
    finally:
        context.reset_graph()
        ttml.close_device_mesh()
        report['device_session_seconds'] = time.monotonic() - start
        (output / 'result.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    assert report['passed'], [(case['valid_keys'], case['gates']) for case in report['cases']]


if __name__ == '__main__':
    main()
