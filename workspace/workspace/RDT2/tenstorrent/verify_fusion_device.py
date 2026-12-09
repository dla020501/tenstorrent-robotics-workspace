"""One bounded FP32 fusion check, on logical NPU 5 only; no training loop."""
import json
import os
import time
from pathlib import Path

import torch
# Fixed, reproducible process-local UMD filter; set before importing TTNN.
# A filtered cluster renumbers /dev/tenstorrent/5 to logical chip zero.
os.environ['TT_VISIBLE_DEVICES'] = '5'
import ttnn
from tenstorrent.native_program import NativeProgram
from models.rdt.blocks import modulate
from models.rdt.norm import RMSNorm


def device_handles():
    found = set()
    for fd in Path('/proc/self/fd').iterdir():
        if fd.exists():
            target = os.readlink(fd)
            if target.startswith('/dev/tenstorrent/'):
                found.add(int(Path(target).name))
    return sorted(found)


def main():
    initial = Path('outputs/tenstorrent/fusion_device/attempt.json')
    initial.parent.mkdir(parents=True, exist_ok=True)
    initial_report = {'pid': os.getpid(), 'stage': 'CPU preparation',
                      'launches_completed': 0, 'passed': False}
    initial.write_text(json.dumps(initial_report))
    (initial.parent / 'result.json').write_text(json.dumps(initial_report))
    torch.set_num_threads(4)
    torch.manual_seed(20261103)
    output = Path('outputs/tenstorrent/fusion_device')
    output.mkdir(parents=True, exist_ok=True)
    norm = RMSNorm(1024, eps=1e-5)
    with torch.no_grad():
        norm.weight.normal_(mean=1.0, std=0.2)
    x = torch.randn(1, 28, 1024, requires_grad=True)
    scale = torch.randn(1, 1024, requires_grad=True)
    shift = torch.randn(1, 1024, requires_grad=True)
    dy = torch.randn_like(x)
    expected = modulate(norm(x), shift, scale)
    gradients = torch.autograd.grad(expected, (x, norm.weight, scale, shift), dy)
    padded = torch.zeros(32, 1024)
    padded[:28] = x.detach()[0]
    grad = torch.zeros_like(padded)
    grad[:28] = dy[0]
    weight = torch.zeros_like(padded)
    modulation = torch.zeros_like(padded)
    bias = torch.zeros_like(padded)
    weight[0] = norm.weight.detach()
    modulation[0] = scale.detach()[0]
    bias[0] = shift.detach()[0]
    cpu = [padded, weight, modulation, bias, grad] + [torch.zeros_like(padded) for _ in range(5)]
    host = [ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT) for t in cpu]
    specs = [('rms_adaln_forward', [0, 1, 2, 3, 5], 1),
             ('rms_adaln_grad_input', [0, 1, 2, 4, 6], 1),
             ('rms_adaln_grad_parameters', [0, 1, 2, 4, 7, 8, 9], 3)]
    compiled = [NativeProgram(Path('outputs/tenstorrent/fusion_compile') / f'{name}.json')
                for name, _, _ in specs]
    assert not device_handles(), device_handles()
    start = time.monotonic()
    report = {'pid': os.getpid(), 'passed': False, 'stage': 'NPU check',
              'requested_logical_device': 0, 'restricted_pci_device': 5, 'shape': [1, 28, 1024],
              'dtype': 'float32', 'launches_completed': 0,
              'atol_forward': 1e-4, 'atol_backward': 1e-3, 'rtol': 1e-4}
    device = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), physical_device_ids=[0])
    try:
        report['opened_device_files'] = device_handles()
        (output / 'ownership.json').write_text(json.dumps(report, indent=2))
        assert report['opened_device_files'] == [5], report
        tensors = [ttnn.to_device(t, device, memory_config=ttnn.DRAM_MEMORY_CONFIG) for t in host]
        evidence = {'inputs': cpu, 'expected_forward': expected.detach(),
                    'expected_gradients': gradients}
        report['gradient_max_abs'] = {}
        for stage, (code, (_, indices, _)) in enumerate(zip(compiled, specs)):
            code(*(tensors[i] for i in indices))
            ttnn.synchronize_device(device)
            report['launches_completed'] += 1
            if stage == 0:
                actual = ttnn.to_torch(tensors[5])[:28].unsqueeze(0)
                evidence['actual_forward'] = actual
                torch.save(evidence, output / 'evidence.pt')
                report['forward_max_abs'] = (actual - expected).abs().max().item()
                # Stop before spending any backward launches on a bad forward.
                torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
            elif stage == 1:
                actual = ttnn.to_torch(tensors[6])[:28].unsqueeze(0)
                evidence['actual_grad_x'] = actual
                torch.save(evidence, output / 'evidence.pt')
                report['gradient_max_abs']['x'] = (actual - gradients[0]).abs().max().item()
                torch.testing.assert_close(actual, gradients[0], atol=1e-3, rtol=1e-4)
            else:
                actual_grads = [ttnn.to_torch(tensors[7])[0],
                                ttnn.to_torch(tensors[8])[0].unsqueeze(0),
                                ttnn.to_torch(tensors[9])[0].unsqueeze(0)]
                evidence['actual_grad_parameters'] = actual_grads
                torch.save(evidence, output / 'evidence.pt')
                for name, actual, reference in zip(['weight', 'scale', 'shift'], actual_grads, gradients[1:]):
                    report['gradient_max_abs'][name] = (actual - reference).abs().max().item()
                    torch.testing.assert_close(actual, reference, atol=1e-3, rtol=1e-4)
        report['passed'] = True
    finally:
        ttnn.close_mesh_device(device)
        report['device_session_seconds'] = time.monotonic() - start
        report['handles_after_close'] = device_handles()
        (output / 'result.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
