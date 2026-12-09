"""TTML autograd integration for the qualified FP32 RMSNorm/AdaLN programs.

Initial production-shape bridge: batch 1, hidden 1024, 28 action/register
positions. Requires a built TTML matching the loaded TTNN. The custom VJP and
one stock mixed-precision AdamW update have independent on-device evidence;
this is not yet integrated into the complete RDT2 model.
"""
from pathlib import Path

import ttnn
import ttml

from tenstorrent.native_program import NativeProgram


class FusedRMSAdaLN(ttml.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, scale, shift, programs):
        # TTML's default get_value() requests HALF even for FP32 leaves.
        # This bridge was qualified in FP32; do not silently autocast here.
        values = [tensor.get_value(ttml.autograd.PreferredPrecision.FULL)
                  for tensor in (x, weight, scale, shift)]
        assert list(values[0].shape) == [1, 1, 28, 1024]
        assert all(list(v.shape) == [1, 1, 1, 1024] for v in values[1:])
        assert all(v.dtype == ttnn.float32 for v in values)
        device = values[0].device()
        assert device is not None
        packed = []
        for value in values:
            length = value.shape[2]
            padded = ttnn.pad(value, [(0, 0), (0, 0), (0, 32 - length), (0, 0)], value=0.0)
            packed.append(ttnn.reshape(padded, (32, 1024)))
        out = ttnn.empty((32, 1024), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                         device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        programs['forward'](*packed, out)
        ctx.save_for_backward(*packed[:3])
        ctx.programs = programs
        # Do not expose padded tokens to attention or the loss.
        return ttnn.reshape(ttnn.slice(out, (0, 0), (28, 1024)), (1, 1, 28, 1024))

    @staticmethod
    def backward(ctx, grad_output):
        x, weight, scale = ctx.saved_tensors
        grad_output = ttnn.typecast(grad_output, ttnn.float32)
        padded = ttnn.pad(grad_output, [(0, 0), (0, 0), (0, 4), (0, 0)], value=0.0)
        dy = ttnn.reshape(padded, (32, 1024))
        buffers = [ttnn.empty((32, 1024), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                              device=x.device(), memory_config=ttnn.DRAM_MEMORY_CONFIG)
                   for _ in range(4)]
        ctx.programs['grad_input'](x, weight, scale, dy, buffers[0])
        ctx.programs['grad_parameters'](x, weight, scale, dy, *buffers[1:])
        dx = ttnn.reshape(ttnn.slice(buffers[0], (0, 0), (28, 1024)), (1, 1, 28, 1024))
        # For this batch-one bridge, row-zero partials are the full gradients.
        # No host summation or host optimizer state is used.
        parameter_gradients = [ttnn.reshape(ttnn.slice(value, (0, 0), (1, 1024)), (1, 1, 1, 1024))
                               for value in buffers[1:]]
        return dx, *parameter_gradients


class RMSAdaLNPrograms:
    """Prepared program lifetime, shared across layers with these exact shapes."""
    def __init__(self):
        root = Path('outputs/tenstorrent/fusion_compile')
        self.programs = {name: NativeProgram(root / (kernel + '.json')) for name, kernel in [
            ('forward', 'rms_adaln_forward'), ('grad_input', 'rms_adaln_grad_input'),
            ('grad_parameters', 'rms_adaln_grad_parameters')]}

    def __call__(self, x, weight, scale, shift):
        return FusedRMSAdaLN.apply(x, weight, scale, shift, self.programs)
