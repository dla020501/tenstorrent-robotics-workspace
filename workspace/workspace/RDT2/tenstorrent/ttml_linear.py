"""FP32-intermediate one-token RDT projections, preserving BF16 boundaries."""
import ttnn
import ttml

from tenstorrent.ttml_attention import matmul_sfpu
from tenstorrent.sfpu_linear import linear as native_linear


class VectorLinear(ttml.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, programs):
        values = [tensor.get_value(ttml.autograd.PreferredPrecision.NATIVE) for tensor in (x, weight, bias)]
        assert list(values[0].shape)[:3] == [1, 1, 1]
        assert values[0].shape[-1] == values[1].shape[-1]
        ctx.features = values[0].shape[-1]
        assert all(tensor.dtype == ttnn.bfloat16 for tensor in values)
        ctx.requires = tuple(tensor.get_requires_grad() for tensor in (x, weight, bias))
        ctx.programs = programs
        ctx.save_for_backward(*values[:2])
        ctx.config = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
        grid = values[0].device().compute_with_storage_grid_size()
        ctx.grid = ttnn.CoreGrid(x=grid.x, y=grid.y)
        projected = matmul_sfpu(ttnn.typecast(values[0], ttnn.float32),
                                ttnn.typecast(values[1], ttnn.float32), programs, transpose_b=True)
        return ttnn.typecast(ttnn.add(projected, ttnn.typecast(values[2], ttnn.float32)), ttnn.bfloat16)

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        assert dy.dtype == ttnn.bfloat16
        dx = dw = db = None
        if ctx.requires[0]:
            dx = matmul_sfpu(ttnn.typecast(dy, ttnn.float32), ttnn.typecast(weight, ttnn.float32), ctx.programs)
            dx = ttnn.typecast(dx, ttnn.bfloat16)
        if ctx.requires[1]:
            # Batch/token count is exactly one: this is an outer product,
            # without the long accumulation that affects the input adjoint.
            dw = ttnn.matmul(ttnn.reshape(dy, (1, dy.shape[-1])), ttnn.reshape(x, (1, ctx.features)),
                              transpose_a=True, compute_kernel_config=ctx.config, core_grid=ctx.grid)
            dw = ttnn.reshape(dw, tuple(weight.shape))
        if ctx.requires[2]:
            db = dy
        return dx, dw, db


class DirectLinear(ttml.autograd.Function):
    """FM linear forward/VJP with direct tiled SFPU products and FP32 sums."""
    @staticmethod
    def forward(ctx, x, weight, bias, sum_programs):
        value, matrix = [tensor.get_value(ttml.autograd.PreferredPrecision.NATIVE) for tensor in (x,weight)]
        assert value.shape[-2] > 0
        ctx.rows = value.shape[-2]
        ctx.padded_rows = 32*((ctx.rows+31)//32)
        ctx.has_bias = bias is not None
        ctx.requires = (x.get_requires_grad(), weight.get_requires_grad(),
                        bias.get_requires_grad() if ctx.has_bias else False)
        ctx.save_for_backward(value,matrix)
        vector = bias.get_value(ttml.autograd.PreferredPrecision.NATIVE) if ctx.has_bias else None
        if ctx.has_bias:
            ctx.bias_shape = tuple(vector.shape)
            ctx.padded_width = 32*((vector.shape[-1]+31)//32)
            if ctx.rows > 1:
                ctx.sum_program = sum_programs[(ctx.padded_rows,ctx.padded_width)]
        return native_linear(value,matrix,vector)

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        dx = native_linear(dy,ttnn.transpose(weight,-1,-2)) if ctx.requires[0] else None
        dw = native_linear(ttnn.transpose(dy,-1,-2),ttnn.transpose(x,-1,-2)) if ctx.requires[1] else None
        db = None
        if ctx.requires[2]:
            if ctx.rows == 1:
                db = dy
            else:
                padded = ttnn.pad(dy, [(0,0),(0,0),(0,ctx.padded_rows-ctx.rows),(0,ctx.padded_width-dy.shape[-1])], value=0.0)
                output = ttnn.empty((32,ctx.padded_width), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                    device=dy.device(), memory_config=ttnn.DRAM_MEMORY_CONFIG)
                ctx.sum_program(ttnn.reshape(padded,(ctx.padded_rows,ctx.padded_width)),output)
                db = ttnn.reshape(ttnn.slice(output,(0,0),(1,ctx.bias_shape[-1])),ctx.bias_shape)
        return (dx,dw,db) if ctx.has_bias else (dx,dw)
