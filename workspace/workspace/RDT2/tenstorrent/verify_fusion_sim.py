"""Run the TT-Lang kernels in its CPU simulator. No physical NPU is opened."""
import json
import math
from pathlib import Path

import torch
from ttl.sim.ttlang_sim import setup_simulator_imports

setup_simulator_imports()
import ttnn
import ttl
from ttl.sim.math import reduce_sum as simulator_reduce_sum
from ttl.sim.dfb import Block
from ttl.sim.ttnnsim import Tensor
from tenstorrent.kernels.rms_adaln import rms_adaln_forward, rms_adaln_grad_input, rms_adaln_grad_parameters
from tenstorrent.kernels.gated_residual import gated_residual_forward, gated_residual_backward
from tenstorrent.kernels.flow_loss import flow_mse_forward, flow_mse_backward
from tenstorrent.kernels.bf16_rms import bf16_rms_forward, bf16_rms_backward
from tenstorrent.kernels.bf16_silu import bf16_silu_forward, bf16_silu_backward
from tenstorrent.kernels.softmax_backward import fp32_softmax_forward, fp32_softmax_backward, fp32_flash_softmax, fp32_flash_inverse
from tenstorrent.kernels.row_dot import fp32_row_dot, fp32_row_dot_stream
from tenstorrent.kernels.column_sum import bf16_column_sum
from models.rdt.blocks import modulate
from models.rdt.norm import RMSNorm


def reduce_sum_compat(block, *, dims):
    # Installed simulator still requires explicit output shape, while its
    # paired compiler infers it. Adapt only that metadata, not the arithmetic.
    shape = tuple(1 if i in {d % len(block.shape) for d in dims} else n
                  for i, n in enumerate(block.shape))
    return simulator_reduce_sum(block, dims=dims, shape=shape)


def fill_compat(value, *, shape, dtype):
    # The installed simulator lacks the compiler's dtype keyword. Preserve
    # explicit FP32 constants instead of its otherwise hard-coded BF16 fill.
    assert dtype == ttnn.float32
    return Block.from_list([Tensor(torch.full((32, 32), value, dtype=torch.float32),
                                   ttnn.TILE_LAYOUT) for _ in range(math.prod(shape))], shape=shape)


ttl.math.reduce_sum = reduce_sum_compat
ttl.block.fill = fill_compat


def to_sim(value):
    return ttnn.from_torch(value.detach(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)


def seed_rows(value):
    # Parameter/condition vectors are broadcast in the kernel from tile row 0.
    seeded = torch.zeros(value.shape[0], 32, value.shape[-1])
    seeded[:, 0] = value
    return seeded.flatten(0, 1)


def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261103)
    records = []
    # Production H=1024, L=24+4; include batches and boundary zero input.
    for batch, length, width, zero_input in [(1, 28, 128, False), (2, 28, 1024, False), (1, 28, 1024, True)]:
        norm = RMSNorm(width, eps=1e-5)
        with torch.no_grad():
            norm.weight.normal_(mean=1.0, std=0.2)
        x = (torch.zeros(batch, length, width) if zero_input else torch.randn(batch, length, width)).requires_grad_()
        scale = torch.randn(batch, width, requires_grad=True)
        shift = torch.randn(batch, width, requires_grad=True)
        dy = torch.randn_like(x)
        expected = modulate(norm(x), shift, scale)
        gradients = torch.autograd.grad(expected, (x, norm.weight, scale, shift), dy)
        padded_x = torch.zeros(batch, 32, width)
        padded_dy = torch.zeros_like(padded_x)
        padded_x[:, :length] = x.detach()
        padded_dy[:, :length] = dy
        sx = to_sim(padded_x.flatten(0, 1))
        sw = to_sim(seed_rows(norm.weight.detach().expand(batch, -1)))
        ss = to_sim(seed_rows(scale.detach()))
        sb = to_sim(seed_rows(shift.detach()))
        sd = to_sim(padded_dy.flatten(0, 1))
        sy = to_sim(torch.zeros(batch * 32, width))
        sdx = to_sim(torch.zeros(batch * 32, width))
        sdw = to_sim(torch.zeros(batch * 32, width))
        sds = to_sim(torch.zeros(batch * 32, width))
        sdb = to_sim(torch.zeros(batch * 32, width))
        rms_adaln_forward(sx, sw, ss, sb, sy)
        rms_adaln_grad_input(sx, sw, ss, sd, sdx)
        rms_adaln_grad_parameters(sx, sw, ss, sd, sdw, sds, sdb)
        actual = ttnn.to_torch(sy).reshape(batch, 32, width)[:, :length]
        actual_grads = [ttnn.to_torch(sdx).reshape(batch, 32, width)[:, :length],
                        ttnn.to_torch(sdw).reshape(batch, 32, width)[:, 0].sum(0),
                        ttnn.to_torch(sds).reshape(batch, 32, width)[:, 0],
                        ttnn.to_torch(sdb).reshape(batch, 32, width)[:, 0]]
        torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-5)
        errors = {}
        for name, a, b in zip(['x', 'weight', 'scale', 'shift'], actual_grads, gradients):
            torch.testing.assert_close(a, b, atol=3e-5, rtol=3e-4)
            errors[name] = (a - b).abs().max().item()
        records.append({'batch': batch, 'tokens': length, 'hidden': width, 'zero_input': zero_input,
                        'forward_max_abs': (actual - expected).abs().max().item(), 'gradient_max_abs': errors})
    residual_records = []
    for batch, length, width, zero_gate in [(1, 28, 128, False), (2, 28, 1024, False), (1, 28, 1024, True)]:
        x = torch.randn(batch, length, width, requires_grad=True)
        branch = torch.randn_like(x, requires_grad=True)
        gate = (torch.zeros(batch, width) if zero_gate else torch.randn(batch, width)).requires_grad_()
        dy = torch.randn_like(x)
        expected = x + branch * gate.unsqueeze(1)
        gradients = torch.autograd.grad(expected, (x, branch, gate), dy)
        padded_x = torch.zeros(batch, 32, width)
        padded_branch = torch.zeros_like(padded_x)
        padded_dy = torch.zeros_like(padded_x)
        padded_x[:, :length] = x.detach()
        padded_branch[:, :length] = branch.detach()
        padded_dy[:, :length] = dy
        sx, sh, sd = [to_sim(t.flatten(0, 1)) for t in [padded_x, padded_branch, padded_dy]]
        sg = to_sim(seed_rows(gate.detach()))
        sy, sdh, sdg = [to_sim(torch.zeros(batch * 32, width)) for _ in range(3)]
        gated_residual_forward(sx, sh, sg, sy)
        gated_residual_backward(sh, sg, sd, sdh, sdg)
        actual = ttnn.to_torch(sy).reshape(batch, 32, width)[:, :length]
        actual_gradients = [dy, ttnn.to_torch(sdh).reshape(batch, 32, width)[:, :length],
                            ttnn.to_torch(sdg).reshape(batch, 32, width)[:, 0]]
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        errors = {}
        for name, observed, reference in zip(['x', 'branch', 'gate'], actual_gradients, gradients):
            torch.testing.assert_close(observed, reference, atol=1e-5, rtol=1e-4)
            errors[name] = (observed - reference).abs().max().item()
        residual_records.append({'batch': batch, 'tokens': length, 'hidden': width,
                                 'zero_gate': zero_gate, 'forward_max_abs': (actual - expected).abs().max().item(),
                                 'gradient_max_abs': errors})
    loss_records = []
    for amplitude in [0.0, 1.0, 64.0]:
        pred = (torch.randn(24, 20) * amplitude).requires_grad_()
        target = torch.randn_like(pred) * amplitude
        expected = torch.nn.functional.mse_loss(pred, target)
        seed = torch.tensor(0.75)
        gradient, = torch.autograd.grad(expected, pred, seed)
        p, t = [to_sim(torch.nn.functional.pad(value.detach(), (0, 12, 0, 8)))
                for value in (pred, target)]
        sy, sdx = [to_sim(torch.zeros(32, 32)) for _ in range(2)]
        dy = torch.zeros(32, 32)
        dy[0, 0] = seed
        flow_mse_forward(p, t, sy)
        flow_mse_backward(p, t, to_sim(dy), sdx)
        observed = ttnn.to_torch(sy)[0, 0]
        actual_grad = ttnn.to_torch(sdx)[:24, :20]
        torch.testing.assert_close(observed, expected, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(actual_grad, gradient, atol=1e-6, rtol=1e-5)
        loss_records.append({'amplitude': amplitude, 'forward_abs': (observed - expected).abs().item(),
                             'gradient_max_abs': (actual_grad - gradient).abs().max().item()})
    bf16_records = []
    for rows, width, zeros, epsilon in [(32,1024,False,1e-5),(256,128,False,1e-5),
                                        (128,128,False,1e-5),(32,1024,True,1e-5),(1536,1280,False,1e-6)]:
        # The simulator rebinds torch.bfloat16 to float32 at import. The
        # Tensor/Module bfloat16() methods still use the real C++ BF16 dtype.
        norm = RMSNorm(width, eps=epsilon).bfloat16()
        x = (torch.zeros(rows, width) if zeros else torch.randn(rows, width)).bfloat16().requires_grad_()
        dy = torch.randn_like(x)
        expected = norm(x)
        reference, = torch.autograd.grad(expected, x, dy)
        # Model hardware BF16 unpack -> FP32 and FP32 -> BF16 pack at the
        # boundary; the pinned compiler lowers the arithmetic as FP32 tiles.
        sx, sd, sy, sg = [ttnn.from_torch(value.detach().float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
                          for value in [x, dy, torch.zeros_like(x), torch.zeros_like(x)]]
        bf16_rms_forward(sx, sy, epsilon=epsilon)
        bf16_rms_backward(sx, sd, sg, epsilon=epsilon)
        observed = ttnn.to_torch(sy).bfloat16()
        gradient = ttnn.to_torch(sg).bfloat16()
        assert observed.dtype == gradient.dtype == ttnn.bfloat16
        torch.testing.assert_close(observed, expected, atol=1/128, rtol=1/128)
        torch.testing.assert_close(gradient, reference, atol=1/128, rtol=1/128)
        nrmse = ((gradient.float() - reference.float()).norm() / reference.float().norm()).item()
        assert nrmse <= 1e-3, nrmse
        bf16_records.append({'rows': rows, 'width': width, 'zero_input': zeros, 'epsilon':epsilon,
                              'forward_max_abs': (observed.float() - expected.float()).abs().max().item(),
                              'gradient_max_abs': (gradient.float() - reference.float()).abs().max().item(),
                              'gradient_nrmse': nrmse})
    silu_records = []
    for rows,width in [(32,1024),(32,2048),(32,2816),(32,4096),(1536,3424)]:
        x = torch.randn(rows, width).bfloat16().requires_grad_()
        # Include saturation, the derivative's sign change and exact zero.
        x.data[0, :8] = torch.tensor([-80, -10, -2, -1.28, 0, 2, 10, 80]).bfloat16()
        dy = torch.randn_like(x)
        expected = torch.nn.functional.silu(x)
        reference, = torch.autograd.grad(expected, x, dy)
        sx, sd, sy, sg = [to_sim(value.float()) for value in [x, dy, torch.zeros_like(x), torch.zeros_like(x)]]
        bf16_silu_forward(sx, sy)
        bf16_silu_backward(sx, sd, sg)
        observed = ttnn.to_torch(sy).bfloat16()
        gradient = ttnn.to_torch(sg).bfloat16()
        torch.testing.assert_close(observed, expected, atol=1e-5, rtol=1e-3)
        torch.testing.assert_close(gradient, reference, atol=1e-5, rtol=1e-3)
        error = ((gradient.float() - reference.float()).norm() / reference.float().norm()).item()
        assert error <= 1e-4, error
        silu_records.append({'rows':rows,'width': width, 'gradient_nrmse': error,
                             'forward_max_abs': (observed.float() - expected.float()).abs().max().item()})
    logits = torch.randn(8, 32, 32, requires_grad=True)
    probability = torch.softmax(logits, dim=-1)
    seed = torch.randn_like(probability)
    reference, = torch.autograd.grad(probability, logits, seed)
    sp, sd, sg = [to_sim(value.reshape(256, 32)) for value in [probability, seed, torch.zeros_like(seed)]]
    fp32_softmax_backward(sp, sd, sg)
    observed = ttnn.to_torch(sg).reshape_as(reference)
    torch.testing.assert_close(observed, reference, atol=1e-6, rtol=1e-5)
    softmax_backward_error = (observed - reference).abs().max().item()
    sx = to_sim(logits.reshape(256, 32))
    maximum = logits.amax(-1, keepdim=True).expand_as(logits)
    fp32_softmax_forward(sx, to_sim(maximum.reshape(256, 32)), sg)
    torch.testing.assert_close(ttnn.to_torch(sg).reshape_as(probability), probability, atol=1e-6, rtol=1e-5)
    softmax_forward_error = (ttnn.to_torch(sg).reshape_as(probability) - probability).abs().max().item()
    se, si = to_sim(torch.zeros(256, 32)), to_sim(torch.zeros(256, 32))
    fp32_flash_softmax(sx, to_sim(maximum.reshape(256, 32)), se)
    fp32_flash_inverse(se, si)
    exp = (logits - maximum).exp()
    reciprocal = exp.sum(-1, keepdim=True).reciprocal().expand_as(exp)
    torch.testing.assert_close(ttnn.to_torch(se).reshape_as(exp), exp, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(ttnn.to_torch(si).reshape_as(exp), reciprocal, atol=1e-6, rtol=1e-5)
    flash_error = (ttnn.to_torch(se).reshape_as(exp) - exp).abs().max().item()
    real_logits = torch.randn(256, 416, requires_grad=True)
    real_probability = torch.softmax(real_logits, dim=-1)
    real_seed = torch.randn_like(real_logits)
    real_gradient, = torch.autograd.grad(real_probability, real_logits, real_seed)
    real_out = to_sim(torch.zeros(256, 416))
    fp32_softmax_forward(to_sim(real_logits), to_sim(real_logits.amax(-1, keepdim=True).expand_as(real_logits)), real_out)
    torch.testing.assert_close(ttnn.to_torch(real_out), real_probability, atol=1e-6, rtol=1e-5)
    real_forward_error = (ttnn.to_torch(real_out) - real_probability).abs().max().item()
    fp32_softmax_backward(to_sim(real_probability), to_sim(real_seed), real_out)
    torch.testing.assert_close(ttnn.to_torch(real_out), real_gradient, atol=1e-6, rtol=1e-5)
    real_backward_error = (ttnn.to_torch(real_out) - real_gradient).abs().max().item()
    row_dot_records = []
    for rows, width in [(8192, 128), (32768, 32)]:
        a, b = torch.randn(rows, width), torch.randn(rows, width)
        reference = (a.double() * b.double()).sum(-1).float()
        out = to_sim(torch.zeros(rows, 32))
        fp32_row_dot(to_sim(a), to_sim(b), out)
        observed = ttnn.to_torch(out)[:, 0]
        torch.testing.assert_close(observed, reference, atol=2e-5, rtol=1e-5)
        row_dot_records.append({'rows': rows, 'width': width,
            'max_abs': (observed - reference).abs().max().item(),
            'nrmse': ((observed - reference).norm() / reference.norm()).item()})
    stream_records = []
    for width in [2048, 9216]:
        a, b = torch.randn(32, width), torch.randn(32, width)
        reference = (a.double() * b.double()).sum(-1).float()
        out = to_sim(torch.zeros(32, 32))
        fp32_row_dot_stream(to_sim(a), to_sim(b), out)
        observed = ttnn.to_torch(out)[:, 0]
        torch.testing.assert_close(observed, reference, atol=1e-4, rtol=2e-5)
        stream_records.append({'width': width, 'max_abs': (observed - reference).abs().max().item(),
                               'nrmse': ((observed - reference).norm() / reference.norm()).item()})
    column_records = []
    for rows, width in [(32, 1024), (128, 128), (256, 128)]:
        value = torch.randn(rows, width).bfloat16()
        expected = value.float().sum(0).bfloat16()
        out = to_sim(torch.zeros(32, width))
        bf16_column_sum(to_sim(value.float()), out)
        actual = ttnn.to_torch(out)[0].bfloat16()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        column_records.append({'shape': [rows,width], 'bf16_sum_exact': True})
    output = Path('outputs/tenstorrent/fusion_sim')
    output.mkdir(parents=True, exist_ok=True)
    result = {'npu_executions': 0, 'backend': 'TT-Lang CPU simulator', 'dtype': 'float32',
              'hardware_compilation_verified': False, 'cases': records,
              'programs_per_forward': 1, 'programs_per_backward': 2,
              'gated_residual': {'programs_per_forward': 1, 'programs_per_backward': 1,
                                 'identity_gradient': 'aliases upstream gradient', 'cases': residual_records},
              'flow_mse': {'programs_per_forward': 1, 'programs_per_backward': 1, 'cases': loss_records},
              'bf16_rms': {'internal_dtype': 'float32', 'boundary_casts': 'CPU model of BF16 hardware unpack/pack',
                            'cases': bf16_records},
              'bf16_silu': {'internal_dtype': 'float32', 'cases': silu_records},
              'fp32_softmax_backward': {'max_abs': softmax_backward_error},
              'fp32_softmax_forward': {'max_abs': softmax_forward_error},
              'fp32_flash_softmax': {'exponential_max_abs': flash_error},
              'fp32_softmax_416': {'forward_max_abs': real_forward_error, 'backward_max_abs': real_backward_error},
              'fp32_row_dot': row_dot_records,
              'fp32_row_dot_stream': stream_records,
              'bf16_column_sum': column_records,
              'bf16_boundary_dtype': str(ttnn.bfloat16),
              'simulator_torch_dtype_rebinding_workaround': 'Tensor/Module.bfloat16(), not torch.bfloat16 alias',
              'simulator_signature_adapters': ['reduce_sum infers output shape', 'fill accepts explicit FP32 dtype'],
              'shared_weight_gradient_batch_reduction': 'reference host reduction; device integration pending'}
    (output / 'result.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
