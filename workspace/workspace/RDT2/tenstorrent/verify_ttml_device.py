"""One TTML autograd/AdamW qualification fixture on PCI NPU 5 only.

The custom operation uses FP32; TTML's stock AdamWFullPrecision uses BF16
gradients/visible weights and FP32 master weights/moments. This is a seeded
vector-Jacobian product and one optimizer update, not a full RDT2 train step.
"""
import json
import os
import time
import faulthandler
from pathlib import Path

# Fixed isolation must precede both imports: TTML's atexit hook can trigger
# UMD topology discovery even when no tensor/device was explicitly created.
os.environ['TT_VISIBLE_DEVICES'] = '5'
os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'

import torch
import ttnn
import ttml

from models.rdt.blocks import modulate
from models.rdt.norm import RMSNorm
from tenstorrent.ttml_fusion import RMSAdaLNPrograms
from tenstorrent.verify_fusion_device import device_handles


def main():
    faulthandler.enable()
    output = Path('outputs/tenstorrent/ttml_device')
    output.mkdir(parents=True, exist_ok=True)
    report = {'pid': os.getpid(), 'passed': False, 'stage': 'CPU preparation',
              'restricted_pci_device': 5, 'shape': [1, 1, 28, 1024],
              'scope': 'Fused operation VJP and one stock TTML mixed-precision AdamW update',
              'fusion_dtype': 'float32', 'optimizer_gradient_dtype': 'bfloat16',
              'optimizer_master_dtype': 'float32', 'optimizer_visible_dtype': 'bfloat16'}
    (output / 'attempt.json').write_text(json.dumps(report, indent=2))
    (output / 'result.json').write_text(json.dumps(report, indent=2))
    torch.set_num_threads(4)
    torch.manual_seed(20261103)
    norm = RMSNorm(1024, eps=1e-5)
    with torch.no_grad():
        norm.weight.normal_(1.0, 0.2)
    x = torch.randn(1, 28, 1024, requires_grad=True)
    scale = torch.randn(1, 1024, requires_grad=True)
    shift = torch.randn(1, 1024, requires_grad=True)
    dy = torch.randn_like(x)
    reference = modulate(norm(x), shift, scale)
    originals = [x, norm.weight, scale, shift]
    gradients = torch.autograd.grad(reference, originals, dy)
    shapes = [(1, 1, 28, 1024)] + [(1, 1, 1, 1024)] * 3
    host = [value.detach().reshape(shape).numpy() for value, shape in zip(originals, shapes)]
    programs = RMSAdaLNPrograms()
    assert not device_handles(), device_handles()
    context = ttml.autograd.AutoContext.get_instance()
    start = time.monotonic()
    context.open_device([1, 1], [0])
    try:
        device = context.get_device()
        report['opened_device_files'] = device_handles()
        (output / 'ownership.json').write_text(json.dumps(report, indent=2))
        assert report['opened_device_files'] == [5], report
        report['stage'] = 'TTML forward'
        leaves = [ttml.autograd.Tensor.from_numpy(value, ttnn.TILE_LAYOUT, ttnn.float32)
                  for value in host]
        # TTML from_numpy defaults requires_grad=False (unlike Parameter).
        # Reading an uninitialized gradient through TTNN can segfault.
        for value in leaves:
            value.set_requires_grad(True)
        (output / 'result.json').write_text(json.dumps(report, indent=2))
        actual = programs(*leaves)
        observed = torch.from_numpy(actual.to_numpy(ttnn.float32)).reshape_as(reference)
        evidence = {'inputs': originals, 'dy': dy, 'expected_forward': reference.detach(),
                    'actual_forward': observed, 'expected_gradients': gradients}
        torch.save(evidence, output / 'evidence.pt')
        report['forward_max_abs'] = (observed - reference).abs().max().item()
        torch.testing.assert_close(observed, reference, atol=1e-4, rtol=1e-4)
        report['stage'] = 'TTML backward'
        (output / 'result.json').write_text(json.dumps(report, indent=2))
        seed = ttnn.from_torch(dy.detach().reshape(shapes[0]), dtype=ttnn.float32,
                               layout=ttnn.TILE_LAYOUT, device=device)
        actual.set_grad(seed)
        actual.backward(False)
        assert all(value.is_grad_initialized() for value in leaves)
        observed_gradients = [ttnn.to_torch(value.get_grad()).reshape_as(expected)
                              for value, expected in zip(leaves, gradients)]
        evidence['actual_gradients'] = observed_gradients
        torch.save(evidence, output / 'evidence.pt')
        report['gradient_max_abs'] = {}
        for name, observed, expected in zip(['x', 'weight', 'scale', 'shift'], observed_gradients, gradients):
            report['gradient_max_abs'][name] = (observed - expected).abs().max().item()
            torch.testing.assert_close(observed, expected, atol=1e-3, rtol=1e-4)
        context.reset_graph()
        report['stage'] = 'TTML mixed-precision AdamW'
        (output / 'result.json').write_text(json.dumps(report, indent=2))
        names = ['weight', 'scale', 'shift']
        parameters = ttml.NamedParameters()
        for name, value in zip(names, leaves[1:]):
            # Conversion is on device; no host gradient is fed to the optimizer.
            value.set_grad(ttnn.typecast(value.get_grad(), ttnn.bfloat16))
            parameters[name] = value
        config = ttml.optimizers.AdamWFullPrecisionConfig.make(
            lr=1e-3, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.01)
        optimizer = ttml.optimizers.AdamWFullPrecision(parameters, config)
        # The CPU optimizer is an oracle for the exact inputs consumed by the
        # device optimizer. The separate VJP check above tests those gradients
        # against original PyTorch; it does not accept quantization as FP32 parity.
        quantized_gradients = [ttnn.to_torch(value.get_grad()).float().reshape_as(source)
                               for value, source in zip(leaves[1:], originals[1:])]
        cpu_parameters = [torch.nn.Parameter(value.detach().to(torch.bfloat16).float())
                          for value in originals[1:]]
        cpu_optimizer = torch.optim.AdamW(cpu_parameters, lr=1e-3, betas=(0.9, 0.999),
                                         eps=1e-8, weight_decay=0.01, foreach=False)
        for value, gradient in zip(cpu_parameters, quantized_gradients):
            value.grad = gradient
        optimizer.step()
        cpu_optimizer.step()
        state = optimizer.get_state_dict()
        report['optimizer_steps'] = state['steps']
        assert report['optimizer_steps'] == 1
        report['optimizer_max_abs'] = {}
        evidence['optimizer'] = {}
        for name, leaf, expected in zip(names, leaves[1:], cpu_parameters):
            references = {'master_weights': expected.detach(),
                          'exp_avg': cpu_optimizer.state[expected]['exp_avg'],
                          'exp_avg_sq': cpu_optimizer.state[expected]['exp_avg_sq']}
            report['optimizer_max_abs'][name] = {}
            evidence['optimizer'][name] = {}
            for key, expected_value in references.items():
                observed = torch.from_numpy(state[key][name].to_numpy(ttnn.float32)).reshape_as(expected_value)
                evidence['optimizer'][name][key] = {'actual': observed, 'expected': expected_value}
                report['optimizer_max_abs'][name][key] = (observed - expected_value).abs().max().item()
            assert leaf.get_value(ttml.autograd.PreferredPrecision.NATIVE).dtype == ttnn.bfloat16
            evidence['optimizer'][name]['visible_weights'] = {
                'actual': torch.from_numpy(leaf.to_numpy(ttnn.float32)).reshape_as(expected),
                'expected': evidence['optimizer'][name]['master_weights']['actual'].to(torch.bfloat16).float()}
        torch.save(evidence, output / 'evidence.pt')
        report['stage'] = 'CPU optimizer comparison'
    finally:
        context.reset_graph()
        ttml.close_device_mesh()
        report['device_session_seconds'] = time.monotonic() - start
        report['handles_after_close'] = device_handles()
        (output / 'result.json').write_text(json.dumps(report, indent=2))
    for values in evidence['optimizer'].values():
        for key, pair in values.items():
            torch.testing.assert_close(pair['actual'], pair['expected'],
                                       atol=0.0 if key == 'visible_weights' else 2e-6,
                                       rtol=0.0 if key == 'visible_weights' else 2e-4)
    report['passed'] = True
    report['stage'] = 'complete'
    (output / 'result.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
