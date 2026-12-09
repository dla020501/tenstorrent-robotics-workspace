"""One full FM VJP against independent Math and original Flash references.

Reuses the saved CPU oracle and fixed inputs. No optimizer repeat or checkpoint
I/O; all 250 gradient gates retain their original thresholds. Only NPU 5 opens.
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

from tenstorrent.checkpoint_layout import from_ttml_layout
from tenstorrent.ttml_fm import TTMLFMExpert
from tenstorrent.verify_fm_device import make_native_fixture, device_handles


def main():
    torch.set_num_threads(4)
    root = Path('outputs/tenstorrent/fm_device')
    output = root / 'direct_sfpu_attention'
    output.mkdir(exist_ok=True)
    parent = json.loads((root / 'result.json').read_text())
    expected = torch.load(root / 'gradients.pt', weights_only=True, map_location='cpu')['expected']
    math_evidence = torch.load(root / 'math_cpu_evidence.pt', weights_only=True, map_location='cpu')
    math_expected = math_evidence['expected']
    evidence = torch.load(root / 'cpu_evidence.pt', weights_only=True, map_location='cpu')
    source = Path('outputs/tenstorrent/checkpoint')
    cfg = json.loads((source / 'source.json').read_text())['config']
    weights = torch.load((source / 'weights_path.txt').read_text(), weights_only=True, mmap=True, map_location='cpu')
    for width in {cfg['rdt']['hidden_size'], 2 * cfg['rdt']['hidden_size'],
                  weights['model.blocks.0.ffn.w1.weight'].shape[0], weights['model.final_layer.ffn.fc1.weight'].shape[0]}:
        for kernel in ['bf16_silu_forward', 'bf16_silu_backward']:
            assert Path('outputs/tenstorrent/fusion_compile', f'{kernel}_32_{width}.json').is_file()
    report = {'passed': False, 'pid': os.getpid(), 'restricted_pci_device': 5,
              'self_attention_backend': 'native FP32 SFPU mathematical SDPA, checkpoint use_flash_attn=true',
              'cross_attention_backend': 'native FP32 SFPU products and softmax',
              'thresholds': parent['thresholds'], 'checkpoint_revision': parent['checkpoint_revision'],
              'math_thresholds': {'gradient_nrmse': 0.01, 'gradient_cosine': 0.9999, 'forward_nrmse': 0.01},
              'source_sha256': {name: hashlib.sha256(Path('tenstorrent', name).read_bytes()).hexdigest()
                                for name in ['ttml_fm.py', 'ttml_ops.py', 'ttml_attention.py', 'ttml_linear.py']},
              'direct_linear_source_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in [Path('tenstorrent/sfpu_linear.py'), *sorted(Path('tenstorrent/kernels').glob('sfpu_linear_*.cpp'))]},
              'gain_program_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in sorted(Path('outputs/tenstorrent/fusion_compile').glob('bf16_column_sum_*.json'))},
              'attention_program_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in sorted(Path('outputs/tenstorrent/fusion_compile').glob('fp32_*.json'))}}
    (output / 'result.json').write_text(json.dumps(report, indent=2))
    assert not device_handles(), device_handles()
    context = ttml.autograd.AutoContext.get_instance()
    start = time.monotonic()
    context.open_device([1, 1], [0])
    try:
        report['opened_device_files'] = device_handles()
        assert report['opened_device_files'] == [5]
        model = TTMLFMExpert(cfg, weights)
        inputs, timestep, cache, mask = make_native_fixture(evidence, cfg, context.get_device(), model.padded_tokens)
        loss = model.loss(*inputs, timestep, cache, mask)
        observed = torch.from_numpy(model.trace['prediction'].to_numpy(ttnn.float32)).reshape_as(evidence['expected_forward'])
        report['forward_nrmse'] = ((observed - evidence['expected_forward'].float()).norm()
                                   / evidence['expected_forward'].float().norm()).item()
        report['math_forward_nrmse'] = ((observed - math_evidence['expected_forward'].float()).norm()
                                       / math_evidence['expected_forward'].float().norm()).item()
        report['loss'] = float(loss.to_numpy(ttnn.float32).reshape(-1)[0])
        trace = {name: torch.from_numpy(value.to_numpy(ttnn.float32)) for name, value in model.trace.items()}
        torch.save({'actual_forward': observed, 'actual_loss': torch.tensor(report['loss']), 'actual_trace': trace},
                   output / 'device_evidence.pt')
        oracle = torch.nn.functional.mse_loss(observed, trace['loss_target'].reshape_as(observed))
        report['loss_internal_absolute_error'] = abs(report['loss'] - oracle.item())
        torch.testing.assert_close(observed, evidence['expected_forward'].float(), atol=0.04, rtol=0.04)
        torch.testing.assert_close(torch.tensor(report['loss']), evidence['expected_loss'], atol=0.02, rtol=0.02)
        assert report['loss_internal_absolute_error'] <= 1e-6 + 1e-5 * abs(oracle.item())
        assert torch.equal(trace['loss_target'].reshape_as(observed), (evidence['actions'] - evidence['noise']).float())
        loss.backward(False)
        assert {name for name, p in model.parameters.items() if p.is_grad_initialized()} == set(expected)
        gradients = {}
        report['gradient_errors'] = {}
        report['math_gradient_errors'] = {}
        for name, ref in expected.items():
            value = ttnn.to_torch(model.parameters[name].get_grad()).float()
            value = from_ttml_layout(name, value, model.original_shapes[name], model.kv_heads, model.head_dim)
            gradients[name] = value.to(torch.bfloat16)
            report['gradient_errors'][name] = {
                'nrmse': ((value - ref.float()).norm() / ref.float().norm().clamp_min(1e-12)).item(),
                'cosine': torch.nn.functional.cosine_similarity(value.flatten(), ref.float().flatten(), dim=0).item()}
            ref_math = math_expected[name].float()
            report['math_gradient_errors'][name] = {
                'nrmse': ((value - ref_math).norm() / ref_math.norm().clamp_min(1e-12)).item(),
                'cosine': torch.nn.functional.cosine_similarity(value.flatten(), ref_math.flatten(), dim=0).item()}
        partials = [ttnn.to_torch(branch.get_grad()).float() for branch in model.condition_branches]
        torch.save({'actual': gradients, 'condition_partials': partials}, output / 'gradients.pt')
        report['gradient_gate_failures'] = [name for name, errors in report['gradient_errors'].items()
            if not torch.isfinite(torch.tensor(errors['nrmse'])) or errors['nrmse'] > 0.08 or errors['cosine'] < 0.995]
        report['math_gradient_gate_failures'] = [name for name, errors in report['math_gradient_errors'].items()
            if not torch.isfinite(torch.tensor(errors['nrmse'])) or errors['nrmse'] > 0.01 or errors['cosine'] < 0.9999]
        report['math_gate_passed'] = not report['math_gradient_gate_failures'] and report['math_forward_nrmse'] <= 0.01
        report['passed'] = not report['gradient_gate_failures'] and report['forward_nrmse'] <= 0.03
    finally:
        context.reset_graph()
        ttml.close_device_mesh()
        report['device_session_seconds'] = time.monotonic() - start
        (output / 'result.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({key: value for key, value in report.items() if key not in ['gradient_errors', 'math_gradient_errors']}, indent=2))
    assert report['passed'], report['gradient_gate_failures']


if __name__ == '__main__':
    main()
