"""Production condition-projection forward/all-gradient check on NPU 5."""
import json
import hashlib
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES'] = '5'
os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'

import torch
import ttnn
import ttml

from tenstorrent.native_program import NativeProgram
from tenstorrent.ttml_linear import VectorLinear
from tenstorrent.sfpu_linear import linear as direct_linear
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    root = Path('outputs/tenstorrent/fm_device')
    source = Path('outputs/tenstorrent/checkpoint')
    weights = torch.load((source / 'weights_path.txt').read_text(), weights_only=True, mmap=True, map_location='cpu')
    evidence = torch.load(root / 'sfpu_cross_attention/device_evidence.pt', weights_only=True, map_location='cpu')
    grads = torch.load(root / 'sfpu_cross_attention/gradients.pt', weights_only=True, mmap=True, map_location='cpu')['actual']
    output = Path('outputs/tenstorrent/condition_linear_direct_sfpu')
    output.mkdir(exist_ok=True)
    report = {'passed': False, 'pid': os.getpid(), 'restricted_pci_device': 5,
              'torch_version': torch.__version__,
              'source_sha256': {name: hashlib.sha256(Path('tenstorrent', name).read_bytes()).hexdigest()
                                 for name in ['ttml_linear.py', 'ttml_attention.py']},
              'direct_linear_source_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in [Path('tenstorrent/sfpu_linear.py'), *sorted(Path('tenstorrent/kernels').glob('sfpu_linear_*.cpp'))]},
              'thresholds': {'gradient_nrmse': 1e-3, 'backward_atol': 1e-7, 'rtol': 1/128}, 'cases': []}
    (output / 'result.json').write_text(json.dumps(report, indent=2))
    programs = {}
    for manifest in sorted(Path('outputs/tenstorrent/fusion_compile').glob('fp32_row_dot_*.json')):
        program = NativeProgram(manifest)
        shape = tuple(program.program['shapes'][0])
        assert shape not in programs, shape
        programs[shape] = program
    inputs = torch.load(root / 'cpu_evidence.pt', weights_only=True, map_location='cpu')
    state0 = inputs['state'].to(torch.bfloat16)
    state2 = torch.nn.functional.silu(torch.nn.functional.linear(state0, weights['state_adaptor.0.weight'], weights['state_adaptor.0.bias']))
    state4 = torch.nn.functional.silu(torch.nn.functional.linear(state2, weights['state_adaptor.2.weight'], weights['state_adaptor.2.bias']))
    frequency = torch.exp(-torch.log(torch.tensor(10000.0)) * torch.arange(128).float() / 128)
    phase = inputs['timestep'].reshape(1, 1) * frequency
    time0 = torch.cat([phase.cos(), phase.sin()], -1).to(torch.bfloat16).reshape(1, 1, 256)
    time2 = torch.nn.functional.silu(torch.nn.functional.linear(time0, weights['model.t_embedder.mlp.0.weight'], weights['model.t_embedder.mlp.0.bias']))
    vector_inputs = {'state_adaptor.0': state0, 'state_adaptor.2': state2, 'state_adaptor.4': state4,
                     'model.t_embedder.mlp.0': time0, 'model.t_embedder.mlp.2': time2}
    cases = []
    for prefix in ['model.blocks.0.adaLN_modulation.1', 'model.final_layer.adaLN_modulation.1', *vector_inputs]:
        if prefix in vector_inputs:
            x = vector_inputs[prefix].detach().requires_grad_()
        else:
            x = evidence['actual_trace']['timestep_condition'].reshape(1, 1, 2048).to(torch.bfloat16)
            x = torch.nn.functional.silu(x).detach().requires_grad_()
        w = weights[prefix + '.weight'].to(torch.bfloat16).detach().requires_grad_()
        b = weights[prefix + '.bias'].to(torch.bfloat16).detach().requires_grad_()
        dy = grads[prefix + '.bias'].reshape(1, 1, -1)
        expected = torch.nn.functional.linear(x, w, b)
        gradient = torch.autograd.grad(expected, (x, w, b), dy)
        assert (w.shape[0], 32 * ((w.shape[1] + 31) // 32)) in programs
        assert (32 * ((w.shape[1] + 31) // 32), w.shape[0]) in programs
        cases.append((prefix, [x.detach(), w.detach(), b.detach()], dy, expected.detach(), gradient))
    assert not device_handles(), device_handles()
    context = ttml.autograd.AutoContext.get_instance()
    start = time.monotonic()
    context.open_device([1, 1], [0])
    try:
        report['opened_device_files'] = device_handles()
        assert report['opened_device_files'] == [5]
        for prefix, values, dy, expected, gradients in cases:
            native = [ttml.autograd.Tensor.from_numpy(value.float().reshape(shape).numpy(), ttnn.TILE_LAYOUT, ttnn.bfloat16)
                      for value, shape in zip(values, [(1, 1, 1, values[0].shape[-1]),
                                                       (1, 1, values[1].shape[0], values[1].shape[1]),
                                                       (1, 1, 1, values[1].shape[0])])]
            for tensor in native:
                tensor.set_requires_grad(True)
            seed = ttnn.from_torch(dy.reshape(1, 1, 1, -1), dtype=ttnn.bfloat16,
                                   layout=ttnn.TILE_LAYOUT, device=context.get_device())
            actual = VectorLinear.apply(*native, programs)
            actual.set_grad(seed)
            actual.backward(False)
            observed = torch.from_numpy(actual.to_numpy(ttnn.float32)).reshape_as(expected)
            observed_grads = [ttnn.to_torch(tensor.get_grad()).float().reshape_as(ref) for tensor, ref in zip(native, gradients)]
            record = {'prefix': prefix, 'input_dim': values[0].shape[-1], 'output_dim': values[1].shape[0],
                       'forward_exact': torch.equal(observed, expected.float()),
                       'forward_max_abs': (observed - expected.float()).abs().max().item(), 'errors': {}}
            report['cases'].append(record)
            for name, a, b in zip(['input', 'weight', 'bias'], observed_grads, gradients):
                record['errors'][name] = ((a - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()
            # BF16 operands with FP32 output force FP32 partial-sum storage;
            # this differs from feeding FP32 operands into TF32 FPU unpack.
            config = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4,
                math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
            grid = context.get_device().compute_with_storage_grid_size()
            grid = ttnn.CoreGrid(x=grid.x, y=grid.y)
            x, weight, bias = [tensor.get_value(ttml.autograd.PreferredPrecision.NATIVE) for tensor in native]
            forward = ttnn.matmul(x, weight, transpose_b=True, dtype=ttnn.float32,
                                  compute_kernel_config=config, core_grid=grid)
            forward = ttnn.add(forward, ttnn.typecast(bias, ttnn.float32))
            dx = ttnn.matmul(seed, weight, dtype=ttnn.float32, compute_kernel_config=config, core_grid=grid)
            dw = ttnn.matmul(ttnn.reshape(seed, (1,seed.shape[-1])), ttnn.reshape(x, (1,x.shape[-1])),
                              transpose_a=True, dtype=ttnn.float32, compute_kernel_config=config, core_grid=grid)
            refs = [expected, *gradients]
            alternative = [ttnn.to_torch(ttnn.typecast(v, ttnn.bfloat16)).float().reshape_as(ref)
                            for v, ref in zip([forward,dx,dw,seed], refs)]
            record['matrix_engine_fp32_output'] = {name: {
                'nrmse': ((a-ref.float()).norm()/ref.float().norm().clamp_min(1e-12)).item(),
                'max_abs': (a-ref.float()).abs().max().item(),
                'elementwise_passed': bool(torch.all((a-ref.float()).abs() <= (1e-3 if name == 'forward' else 1e-7) + ref.float().abs()/128))}
                for name, a, ref in zip(['forward','input','weight','bias'], alternative, refs)}
            direct = [direct_linear(x,weight,bias), direct_linear(seed,ttnn.transpose(weight,-1,-2)),
                      direct_linear(ttnn.transpose(seed,-1,-2),ttnn.transpose(x,-1,-2)), seed]
            direct = [ttnn.to_torch(a).float().reshape_as(ref) for a,ref in zip(direct,refs)]
            record['direct_sfpu'] = {name: {
                'nrmse': ((a-ref.float()).norm()/ref.float().norm().clamp_min(1e-12)).item(),
                'max_abs': (a-ref.float()).abs().max().item(),
                'elementwise_passed': bool(torch.all((a-ref.float()).abs() <= (1e-3 if name == 'forward' else 1e-7) + ref.float().abs()/128))}
                for name,a,ref in zip(['forward','input','weight','bias'],direct,refs)}
            torch.save({'expected': expected, 'actual': observed, 'expected_gradients': gradients,
                        'actual_gradients': observed_grads, 'matrix_engine_fp32_output': alternative,
                        'direct_sfpu': direct}, output / (prefix.replace('.', '_') + '.pt'))
            (output / 'result.json').write_text(json.dumps(report, indent=2))
            torch.testing.assert_close(observed, expected.float(), atol=1e-3, rtol=1/128)
            for a, b in zip(observed_grads, gradients):
                torch.testing.assert_close(a, b.float(), atol=1e-7, rtol=1/128)
            assert all(error <= 1e-3 for error in record['errors'].values()), record
            context.reset_graph()
        report['direct_sfpu_passed'] = all(all(e['nrmse'] <= 1e-3 and e['elementwise_passed']
            for e in case['direct_sfpu'].values()) for case in report['cases'])
        report['passed'] = report['direct_sfpu_passed']
        report['matrix_engine_fp32_output_passed'] = all(all(e['nrmse'] <= 1e-3 and e['elementwise_passed']
            for e in case['matrix_engine_fp32_output'].values()) for case in report['cases'])
    finally:
        context.reset_graph()
        ttml.close_device_mesh()
        report['device_session_seconds'] = time.monotonic() - start
        (output / 'result.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    assert report['passed']


if __name__ == '__main__':
    main()
