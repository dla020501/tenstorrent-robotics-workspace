"""Replay actual CPU-captured failing sites with identical native operands/seeds.

All hardware access is isolated to PCI 5. Compare mathematical attention
against both CPU SDPA backends; retain native fused/Flash-rounding diagnostics.
"""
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
from tenstorrent.ttml_ops import PreciseRMS, PreciseGain
from tenstorrent.verify_fusion_device import device_handles


def pack_norm(value):
    value = value.unsqueeze(1) if value.ndim == 3 else value.permute(0, 2, 1, 3)
    return torch.nn.functional.pad(value, (0, 0, 0, 32-value.shape[-2])).contiguous()


def restore_norm(value, shape):
    value = value[..., :shape[1], :]
    return value.squeeze(1) if len(shape) == 3 else value.permute(0, 2, 1, 3)


def metrics(value, reference):
    value, reference = value.float(), reference.float()
    error = ((value-reference).norm()/reference.norm().clamp_min(1e-12)).item()
    return {'nrmse': error, 'max_abs': (value-reference).abs().max().item(),
            'passed': error <= 0.003 and bool(torch.all((value-reference).abs() <= 1e-7 + reference.abs()/128))}


def main():
    torch.set_num_threads(4)
    root = Path('outputs/tenstorrent/backward_sites')
    sites = torch.load(root / 'sites.pt', weights_only=True, map_location='cpu')
    program_root = Path('outputs/tenstorrent/fusion_compile')
    norms = {(rows, width): tuple(NativeProgram(program_root / f'{name}_{rows}_{width}.json')
                for name in ['bf16_rms_forward', 'bf16_rms_backward'])
                for rows, width in [(32, 1024), (256, 128), (128, 128)]}
    gains = {shape: NativeProgram(program_root / f'bf16_column_sum_{shape[0]}_{shape[1]}.json') for shape in norms}
    programs = {name: {32: NativeProgram(program_root / f'fp32_softmax_{name}.json')} for name in ['forward', 'backward']}
    programs['row_dot'] = {(rows, width): NativeProgram(program_root / f'fp32_row_dot_{rows}_{width}.json')
                           for rows, width in [(8192,128), (32768,32), (256,128)]}
    programs.update(flash=NativeProgram(program_root / 'fp32_flash_softmax.json'),
                    inverse=NativeProgram(program_root / 'fp32_flash_inverse.json'))
    report = {'passed': False, 'pid': os.getpid(), 'restricted_pci_device': 5,
              'fixture_sha256': hashlib.sha256((root / 'sites.pt').read_bytes()).hexdigest(),
              'source_sha256': {name: hashlib.sha256(Path('tenstorrent', name).read_bytes()).hexdigest()
                                 for name in ['ttml_attention.py', 'ttml_ops.py']},
              'thresholds': {'nrmse': 0.003, 'atol': 1e-7, 'rtol': 1/128}, 'cases': []}
    output = root / 'device_precise_gain'
    output.mkdir(exist_ok=True)
    (output / 'result.json').write_text(json.dumps(report, indent=2))
    assert not device_handles(), device_handles()
    context = ttml.autograd.AutoContext.get_instance()
    start = time.monotonic()
    context.open_device([1,1], [0])
    try:
        device = context.get_device()
        report['opened_device_files'] = device_handles()
        assert report['opened_device_files'] == [5]
        for site in sites:
            if site['kind'] == 'rms_gain':
                x = ttml.autograd.Tensor.from_numpy(pack_norm(site['x']).float().numpy(), ttnn.TILE_LAYOUT, ttnn.bfloat16)
                weight = ttml.autograd.Tensor.from_numpy(site['weight'].float().reshape(1,1,1,-1).numpy(), ttnn.TILE_LAYOUT, ttnn.bfloat16)
                x.set_requires_grad(True)
                weight.set_requires_grad(True)
                actual = PreciseGain.apply(PreciseRMS.apply(x, norms), weight, gains)
                actual.set_grad(ttnn.from_torch(pack_norm(site['seed']), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device))
                actual.backward(False)
                values = [restore_norm(torch.from_numpy(actual.to_numpy(ttnn.float32)), site['x'].shape),
                          restore_norm(ttnn.to_torch(x.get_grad()), site['x'].shape),
                          ttnn.to_torch(weight.get_grad()).reshape_as(site['dw'])]
                record = {'fixture': site['fixture'], 'site': site['site'], 'kind': 'rms_gain',
                          'errors': {name: metrics(value, site[ref]) for name, value, ref in
                                     zip(['forward','dx','dw'], values, ['expected','dx','dw'])}}
                report['cases'].append(record)
                torch.save({'actual': values}, output / f'{site["fixture"]}_{site["site"]}.pt')
                context.reset_graph()
                continue
            for backend in ['native_fused', 'sfpu_math', 'sfpu_flash_rounding']:
                tensors = [torch.nn.functional.pad(value, (0,0,0,32-value.shape[-2])) for value in site['inputs']]
                inputs = [ttml.autograd.Tensor.from_numpy(value.float().numpy(), ttnn.TILE_LAYOUT, ttnn.bfloat16) for value in tensors]
                for tensor in inputs:
                    tensor.set_requires_grad(True)
                mask = (torch.arange(32) < site['inputs'][0].shape[-2]).reshape(1,1,1,32).expand(1,1,32,32).contiguous()
                mask = ttml.autograd.Tensor.from_numpy(mask.float().numpy(), ttnn.TILE_LAYOUT, ttnn.bfloat16)
                if backend == 'native_fused':
                    actual = ttml.ops.attention.scaled_dot_product_attention(*inputs, mask)
                else:
                    actual = PreciseAttention.apply(*inputs, mask, programs, None, backend == 'sfpu_flash_rounding')
                seed = torch.nn.functional.pad(site['seed'], (0,0,0,32-site['seed'].shape[-2]))
                actual.set_grad(ttnn.from_torch(seed, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device))
                actual.backward(False)
                values = [torch.from_numpy(actual.to_numpy(ttnn.float32))] + [ttnn.to_torch(value.get_grad()) for value in inputs]
                values = [value[..., :site['seed'].shape[-2], :] for value in values]
                record = {'fixture': site['fixture'], 'site': site['site'], 'kind': 'sdpa', 'backend': backend,
                          'flash_errors': {name: metrics(a, b) for name, a, b in
                              zip(['forward','q','k','v'], values, [site['expected'], *site['gradients']])},
                          'math_errors': {name: metrics(a, b) for name, a, b in
                              zip(['forward','q','k','v'], values, [site['math_expected'], *site['math_gradients']])}}
                report['cases'].append(record)
                torch.save({'actual': values}, output / f'{site["fixture"]}_{site["site"]}_{backend}.pt')
                context.reset_graph()
        report['rms_passed'] = all(all(e['passed'] for e in c['errors'].values()) for c in report['cases'] if c['kind'] == 'rms_gain')
        report['fused_sdpa_passed'] = all(all(e['passed'] for e in c['flash_errors'].values())
             for c in report['cases'] if c.get('backend') == 'native_fused')
        report['passed'] = report['rms_passed'] and report['fused_sdpa_passed']
    finally:
        context.reset_graph()
        ttml.close_device_mesh()
        report['device_session_seconds'] = time.monotonic()-start
        (output / 'result.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
