"""One-device audit of Flash BF16 casts against both CPU references."""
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
from tenstorrent.native_program import NativeProgram
from tenstorrent.ttml_attention import PreciseAttention
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    output = Path('outputs/tenstorrent/flash_attention_device')
    output.mkdir(exist_ok=True)
    programs = {name: {32: NativeProgram(Path('outputs/tenstorrent/fusion_compile') / f'fp32_softmax_{name}.json')}
                for name in ['forward', 'backward']}
    programs['flash'] = NativeProgram(Path('outputs/tenstorrent/fusion_compile/fp32_flash_softmax.json'))
    programs['inverse'] = NativeProgram(Path('outputs/tenstorrent/fusion_compile/fp32_flash_inverse.json'))
    programs['row_dot'] = {(rows, width): NativeProgram(Path('outputs/tenstorrent/fusion_compile') / f'fp32_row_dot_{rows}_{width}.json')
                            for rows, width in [(8192, 128), (32768, 32), (256, 128)]}
    cases = []
    for valid in [28, 12, 0]:
        e = torch.load(Path('outputs/tenstorrent/attention_device') / f'evidence_{valid}.pt', weights_only=True)
        q, k, v = [x.detach().requires_grad_() for x in e['inputs']]
        ref = torch.nn.functional.scaled_dot_product_attention(q, k.repeat_interleave(2, 1),
                        v.repeat_interleave(2, 1), attn_mask=e['mask'])
        grads = torch.autograd.grad(ref, (q, k, v), e['seed'])
        cases.append((valid, e, ref.detach(), grads))
    report = {'passed': False, 'pid': os.getpid(), 'restricted_pci_device': 5, 'cases': [],
              'reference': 'PyTorch CPU Flash; same fixtures as mathematical attention qualification',
              'thresholds': {'nrmse': 0.003, 'atol': 1e-3, 'rtol': 1/128},
              'source_sha256': {name: hashlib.sha256(Path('tenstorrent', name).read_bytes()).hexdigest()
                                for name in ['ttml_attention.py', 'kernels/softmax_backward.py']}}
    (output / 'result.json').write_text(json.dumps(report, indent=2))
    assert not device_handles(), device_handles()
    context = ttml.autograd.AutoContext.get_instance()
    start = time.monotonic()
    context.open_device([1, 1], [0])
    try:
        report['opened_device_files'] = device_handles()
        assert report['opened_device_files'] == [5]
        for valid, e, ref, grads in cases:
            inputs = [ttml.autograd.Tensor.from_numpy(x.float().numpy(), ttnn.TILE_LAYOUT, ttnn.bfloat16)
                      for x in e['inputs']]
            for x in inputs:
                x.set_requires_grad(True)
            mask = ttml.autograd.Tensor.from_numpy(e['mask'].float().contiguous().numpy(), ttnn.TILE_LAYOUT, ttnn.bfloat16)
            trace = {}
            actual = PreciseAttention.apply(*inputs, mask, programs, trace, True)
            actual.set_grad(ttnn.from_torch(e['seed'], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=context.get_device()))
            actual.backward(False)
            values = [torch.from_numpy(actual.to_numpy(ttnn.float32))] + [ttnn.to_torch(x.get_grad()).float() for x in inputs]
            record = {'valid_keys': valid, 'errors': {}, 'gates': {}}
            for name, a, b in zip(['forward', 'query', 'key', 'value'], values, [ref, *grads]):
                a, b = a.float(), b.float()
                error = ((a - b).norm() / b.norm().clamp_min(1e-12)).item()
                record['errors'][name] = error
                record['gates'][name] = error <= 0.003 and bool(torch.all((a - b).abs() <= 1e-3 + b.abs()/128))
            torch.save({'actual': values, 'expected': [ref, *grads],
                        'trace': {name: ttnn.to_torch(v).float() for name, v in trace.items()}}, output / f'evidence_{valid}.pt')
            report['cases'].append(record)
            context.reset_graph()
        report['passed'] = all(all(c['gates'].values()) for c in report['cases'])
    finally:
        context.reset_graph()
        ttml.close_device_mesh()
        report['device_session_seconds'] = time.monotonic() - start
        (output / 'result.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    assert report['passed'], report['cases']


if __name__ == '__main__':
    main()
