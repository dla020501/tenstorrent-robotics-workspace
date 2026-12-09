"""Native GQA with FP32 attention intermediates and BF16 model boundaries.

PyTorch's mathematical SDPA backend computes scores, probabilities and its
VJP in FP32 for BF16 operands. CPU Flash has additional BF16 rounding;
the verifier records comparisons with both backends.
"""
import math

import ttnn
import ttml

from tenstorrent.sfpu_linear import linear as native_linear


def matmul_sfpu(a, b, programs, transpose_a=False, transpose_b=False):
    """Batched FP32 SFPU products, directly reading tiled matrix operands."""
    assert a.dtype == b.dtype == ttnn.float32
    left = ttnn.transpose(a, -1, -2) if transpose_a else a
    right = b if transpose_b else ttnn.transpose(b, -1, -2)
    return native_linear(left, right)


class PreciseAttention(ttml.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, mask, programs, trace=None, flash_rounding=False):
        operands = [x.get_value(ttml.autograd.PreferredPrecision.NATIVE) for x in (query, key, value)]
        assert all(x.dtype == ttnn.bfloat16 for x in operands)
        ctx.requires = tuple(x.get_requires_grad() for x in (query, key, value))
        ctx.trace = trace
        ctx.flash_rounding = flash_rounding
        ctx.query_shape = tuple(operands[0].shape)
        ctx.key_shape = tuple(operands[1].shape)
        batch, heads, length, width = ctx.query_shape
        groups = ctx.key_shape[1]
        key_length = ctx.key_shape[2]
        assert length == 32 and key_length % 32 == 0 and width == 128 and heads == 8
        assert not flash_rounding or key_length == 32
        assert batch == 1 and heads % groups == 0
        ctx.repeat = heads // groups
        ctx.scale = 1.0 / math.sqrt(width)
        ctx.row_dot_programs = programs['row_dot']
        q, k, v = operands
        if ctx.repeat != 1:
            expanded = []
            for tensor in (k, v):
                grouped = ttnn.reshape(tensor, (batch * groups, 1, key_length, width))
                expanded.append(ttnn.reshape(ttnn.repeat(grouped, (1, ctx.repeat, 1, 1)), (batch, heads, key_length, width)))
            k, v = expanded
        q, k, v = [ttnn.typecast(tensor, ttnn.float32) for tensor in (q, k, v)]
        logits = matmul_sfpu(q, k, ctx.row_dot_programs, transpose_b=True)
        logits = ttnn.multiply(logits, ctx.scale, fast_and_approximate_mode=False)
        mask_value = ttnn.typecast(mask.get_value(ttml.autograd.PreferredPrecision.NATIVE), ttnn.float32)
        logits = ttnn.where(mask_value, logits, -1e9)
        probability = ttnn.empty((256, key_length), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                 device=q.device(), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        packed_logits = ttnn.reshape(logits, (256, key_length))
        # The pinned TT-Lang compiler cannot lower FP32 reduce_max. Use the
        # native device maximum; only its row-wise offset matters for stability.
        maximum = ttnn.max(logits, dim=3, keepdim=True)
        maximum = ttnn.reshape(ttnn.pad(maximum, [(0, 0), (0, 0), (0, 0), (0, key_length - 1)], value=0.0), (256, key_length))
        if flash_rounding:
            inverse = ttnn.empty_like(probability)
            programs['flash'](packed_logits, maximum, probability)
            programs['inverse'](probability, inverse)
            exponential = ttnn.reshape(probability, (1, 8, 32, 32))
            inverse = ttnn.reshape(inverse, (1, 8, 32, 32))
            probability = ttnn.multiply(exponential, inverse, fast_and_approximate_mode=False)
        else:
            programs['forward'][key_length](packed_logits, maximum, probability)
            probability = ttnn.reshape(probability, (1, 8, 32, key_length))
        # All-masked rows must return zero, as upstream SDPA does.
        probability = ttnn.multiply(probability, mask_value, fast_and_approximate_mode=False)
        if flash_rounding:
            exponential = ttnn.multiply(exponential, mask_value, fast_and_approximate_mode=False)
            rounded = ttnn.typecast(ttnn.typecast(exponential, ttnn.bfloat16), ttnn.float32)
            output = matmul_sfpu(rounded, v, ctx.row_dot_programs)
            denominator = ttnn.slice(inverse, (0, 0, 0, 0), (1, 8, 32, 1))
            output = ttnn.multiply(output, denominator, fast_and_approximate_mode=False)
        else:
            output = matmul_sfpu(probability, v, ctx.row_dot_programs)
        if trace is not None:
            trace.update(logits=logits, probability=probability, output_fp32=output)
        ctx.save_for_backward(q, k, v, probability)
        if flash_rounding:
            ctx.output = ttnn.typecast(output, ttnn.bfloat16)
        ctx.backward_program = programs['backward'][key_length]
        return ttnn.typecast(output, ttnn.bfloat16)

    @staticmethod
    def backward(ctx, grad_output):
        q, k, v, probability = ctx.saved_tensors
        dy = ttnn.typecast(grad_output, ttnn.float32)
        grad_probability = matmul_sfpu(dy, v, ctx.row_dot_programs, transpose_b=True)
        key_length = ctx.key_shape[2]
        grad_logits = ttnn.empty((256, key_length), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                 device=q.device(), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if ctx.flash_rounding:
            ctx.row_dot_programs[(256, 128)](ttnn.reshape(dy, (256, 128)),
                ttnn.reshape(ttnn.typecast(ctx.output, ttnn.float32), (256, 128)), grad_logits)
            delta = ttnn.slice(ttnn.reshape(grad_logits, (1, 8, 32, 32)), (0, 0, 0, 0), (1, 8, 32, 1))
            scores = ttnn.multiply(probability, ttnn.subtract(grad_probability, delta),
                                     fast_and_approximate_mode=False)
            scaled = ttnn.typecast(ttnn.typecast(scores, ttnn.bfloat16), ttnn.float32)
        else:
            ctx.backward_program(ttnn.reshape(probability, (256, key_length)),
                                 ttnn.reshape(grad_probability, (256, key_length)), grad_logits)
            scaled = ttnn.multiply(ttnn.reshape(grad_logits, (1, 8, 32, key_length)), ctx.scale,
                                   fast_and_approximate_mode=False)
        if ctx.trace is not None:
            ctx.trace.update(grad_probability=grad_probability, grad_scores_scaled=scaled)
        gradients = []
        for index, needed in enumerate(ctx.requires):
            if not needed:
                gradients.append(None)
                continue
            if index == 0:
                gradient = matmul_sfpu(scaled, k, ctx.row_dot_programs)
            elif index == 1:
                gradient = matmul_sfpu(scaled, q, ctx.row_dot_programs, transpose_a=True)
            else:
                p = ttnn.typecast(ttnn.typecast(probability, ttnn.bfloat16), ttnn.float32) if ctx.flash_rounding else probability
                gradient = matmul_sfpu(p, dy, ctx.row_dot_programs, transpose_a=True)
            if ctx.flash_rounding and index != 2:
                gradient = ttnn.multiply(gradient, ctx.scale, fast_and_approximate_mode=False)
            if ctx.trace is not None:
                ctx.trace[['query_grad_fp32', 'key_head_grad_fp32', 'value_head_grad_fp32'][index]] = gradient
            # PyTorch's repeated K/V tensors first receive BF16 SDPA gradients,
            # then repeat backward reduces their head groups. Preserve that cast.
            gradient = ttnn.typecast(gradient, ttnn.bfloat16)
            if index != 0 and ctx.repeat != 1:
                batch, groups, length, width = ctx.key_shape
                grouped = ttnn.reshape(ttnn.typecast(gradient, ttnn.float32),
                                       (batch * groups, ctx.repeat, length, width))
                total = ttnn.slice(grouped, (0, 0, 0, 0), (batch * groups, 1, length, width))
                for head in range(1, ctx.repeat):
                    term = ttnn.slice(grouped, (0, head, 0, 0), (batch * groups, head + 1, length, width))
                    total = ttnn.add(total, term)
                gradient = ttnn.typecast(ttnn.reshape(total, ctx.key_shape), ttnn.bfloat16)
            gradients.append(gradient)
        return *gradients, None
