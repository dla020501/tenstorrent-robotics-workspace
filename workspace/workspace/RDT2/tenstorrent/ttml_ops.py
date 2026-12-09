"""Device-only autograd operations missing from TTML's Python operation set."""
import ttnn
import ttml


class Slice(ttml.autograd.Function):
    @staticmethod
    def forward(ctx, x, starts, ends):
        value = x.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        ctx.padding = [(start, size - end) for size, start, end in zip(value.shape, starts, ends)]
        return ttnn.slice(value, starts, ends)

    @staticmethod
    def backward(ctx, dy):
        if any(before for before, _ in ctx.padding):
            # TILE pad rejects front padding. The row-major device kernel
            # supports it; both layout conversions remain on device.
            value = ttnn.pad(ttnn.to_layout(dy, ttnn.ROW_MAJOR_LAYOUT), ctx.padding, value=0.0)
            return ttnn.to_layout(value, ttnn.TILE_LAYOUT)
        return ttnn.pad(dy, ctx.padding, value=0.0)


class Pad(ttml.autograd.Function):
    @staticmethod
    def forward(ctx, x, padding):
        value = x.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        ctx.starts = tuple(p[0] for p in padding)
        ctx.ends = tuple(p[0] + size for p, size in zip(padding, value.shape))
        return ttnn.pad(value, padding, value=0.0)

    @staticmethod
    def backward(ctx, dy):
        return ttnn.slice(dy, ctx.starts, ctx.ends)


class Concat(ttml.autograd.Function):
    @staticmethod
    def forward(ctx, axis, *inputs):
        values = [x.get_value(ttml.autograd.PreferredPrecision.NATIVE) for x in inputs]
        ctx.axis = axis
        ctx.shapes = [tuple(x.shape) for x in values]
        return ttnn.concat(values, dim=axis)

    @staticmethod
    def backward(ctx, dy):
        gradients = []
        offset = 0
        for shape in ctx.shapes:
            starts = [0] * len(shape)
            ends = list(shape)
            starts[ctx.axis] = offset
            ends[ctx.axis] += offset
            gradients.append(ttnn.slice(dy, starts, ends))
            offset += shape[ctx.axis]
        return tuple(gradients)


class Chunk(ttml.autograd.Function):
    """Feature split with one concatenation in backward, no padded partials."""
    @staticmethod
    def forward(ctx, x, chunks):
        value = x.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        assert len(value.shape) == 4 and value.shape[-1] % chunks == 0
        size = value.shape[-1] // chunks
        outputs = []
        for index in range(chunks):
            starts = (0, 0, 0, index * size)
            ends = tuple(value.shape)[:3] + ((index + 1) * size,)
            outputs.append(ttnn.slice(value, starts, ends))
        return tuple(outputs)

    @staticmethod
    def backward(ctx, *gradients):
        return ttnn.concat(list(gradients), dim=3)


class ConditionFork(ttml.autograd.Function):
    """Alias shared conditioning, with PyTorch's reverse-layer BF16 sum order."""
    @staticmethod
    def forward(ctx, x, consumers):
        value = x.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        assert value.dtype == ttnn.bfloat16
        return (value,) * consumers

    @staticmethod
    def backward(ctx, *gradients):
        total = gradients[-1]
        for gradient in reversed(gradients[:-1]):
            total = ttnn.add(total, gradient, fast_and_approximate_mode=False)
        return total


class AddScalar(ttml.autograd.Function):
    @staticmethod
    def forward(ctx, x, scalar):
        value = x.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        assert value.dtype == ttnn.bfloat16
        return ttnn.add(value, scalar, fast_and_approximate_mode=False)

    @staticmethod
    def backward(ctx, dy):
        return dy


class FlowTarget(ttml.autograd.Function):
    """Action minus noise without TTML's default HALF precision reads."""
    @staticmethod
    def forward(ctx,actions,noise):
        a,n=[v.get_value(ttml.autograd.PreferredPrecision.NATIVE) for v in (actions,noise)]
        assert a.dtype==n.dtype and tuple(a.shape)==tuple(n.shape)
        ctx.requires=(actions.get_requires_grad(),noise.get_requires_grad())
        return ttnn.subtract(a,n,**({'fast_and_approximate_mode':False} if a.dtype==ttnn.bfloat16 else {}))

    @staticmethod
    def backward(ctx,dy):
        return dy if ctx.requires[0] else None,ttnn.neg(dy) if ctx.requires[1] else None


class FlowMix(ttml.autograd.Function):
    @staticmethod
    def forward(ctx, actions, noise, timestep):
        a = actions.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        n = noise.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        ctx.dtype = a.dtype
        ctx.requires = (actions.get_requires_grad(), noise.get_requires_grad())
        complement = ttnn.add(ttnn.neg(timestep), 1.0)
        ctx.save_for_backward(timestep, complement)
        # Upstream promotes against FP32 times and rounds once after the sum.
        return ttnn.typecast(ttnn.add(ttnn.multiply(ttnn.typecast(a, ttnn.float32), timestep),
                                      ttnn.multiply(ttnn.typecast(n, ttnn.float32), complement)), a.dtype)

    @staticmethod
    def backward(ctx, dy):
        time, complement = ctx.saved_tensors
        dy = ttnn.typecast(dy, ttnn.float32)
        return tuple(ttnn.typecast(ttnn.multiply(dy, factor), ctx.dtype) if needed else None
                     for factor, needed in zip((time, complement), ctx.requires))


class PreciseSiLU(ttml.autograd.Function):
    """Single BF16 rounding of SiLU forward and its FP32 intermediate VJP."""
    @staticmethod
    def forward(ctx, x, programs):
        value = x.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        assert value.dtype == ttnn.bfloat16
        ctx.shape = tuple(value.shape)
        assert len(ctx.shape) == 4 and ctx.shape[:2] == (1, 1)
        ctx.packed_shape = tuple(32*((size+31)//32) for size in ctx.shape[2:])
        width = ctx.packed_shape[1]
        ctx.programs = programs[ctx.packed_shape] if ctx.packed_shape in programs else programs[width]
        ctx.padding = [(0,0),(0,0),*( (0,padded-size) for padded,size in zip(ctx.packed_shape,ctx.shape[2:]))]
        packed = ttnn.reshape(ttnn.pad(value, ctx.padding, value=0.0), ctx.packed_shape)
        output = ttnn.empty(ctx.packed_shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                            device=value.device(), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ctx.programs[0](packed, output)
        ctx.save_for_backward(packed)
        return ttnn.reshape(ttnn.slice(output, (0,0), ctx.shape[2:]), ctx.shape)

    @staticmethod
    def backward(ctx, dy):
        x, = ctx.saved_tensors
        seed = ttnn.reshape(ttnn.pad(dy, ctx.padding, value=0.0), ctx.packed_shape)
        output = ttnn.empty(ctx.packed_shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                            device=x.device(), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ctx.programs[1](x, seed, output)
        return ttnn.reshape(ttnn.slice(output, (0,0), ctx.shape[2:]), ctx.shape)


class PreciseRMS(ttml.autograd.Function):
    """BF16 normalization boundary with a fused FP32 recomputed backward."""
    @staticmethod
    def forward(ctx, x, programs):
        value = x.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        assert value.dtype == ttnn.bfloat16
        ctx.shape = tuple(value.shape)
        assert ctx.shape[-2] % 32 == 0 and ctx.shape[-1] % 32 == 0
        ctx.packed_shape = (ctx.shape[0] * ctx.shape[1] * ctx.shape[2], ctx.shape[3])
        packed = ttnn.reshape(value, ctx.packed_shape)
        output = ttnn.empty(ctx.packed_shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                            device=value.device(), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ctx.programs = programs[ctx.packed_shape]
        ctx.programs[0](packed, output)
        ctx.save_for_backward(packed)
        return ttnn.reshape(output, ctx.shape)

    @staticmethod
    def backward(ctx, dy):
        x, = ctx.saved_tensors
        assert dy.dtype == ttnn.bfloat16
        output = ttnn.empty(ctx.packed_shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                            device=x.device(), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ctx.programs[1](x, ttnn.reshape(dy, ctx.packed_shape), output)
        return ttnn.reshape(output, ctx.shape)


class PreciseGain(ttml.autograd.Function):
    """BF16 broadcast gain, reducing all token/head gradients before casting."""
    @staticmethod
    def forward(ctx, x, gain, programs):
        value, weight = [tensor.get_value(ttml.autograd.PreferredPrecision.NATIVE) for tensor in (x, gain)]
        assert value.dtype == weight.dtype == ttnn.bfloat16
        ctx.shape, ctx.weight_shape = tuple(value.shape), tuple(weight.shape)
        assert ctx.weight_shape == (1, 1, 1, ctx.shape[-1]) and ctx.shape[-2] % 32 == 0
        ctx.packed_shape = (ctx.shape[0]*ctx.shape[1]*ctx.shape[2], ctx.shape[3])
        ctx.program = programs[ctx.packed_shape]
        ctx.requires = (x.get_requires_grad(), gain.get_requires_grad())
        ctx.save_for_backward(value, weight)
        return ttnn.multiply(value, weight, fast_and_approximate_mode=False)

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        dx = ttnn.multiply(dy, weight, fast_and_approximate_mode=False) if ctx.requires[0] else None
        dw = None
        if ctx.requires[1]:
            # PyTorch rounds the product to BF16, then accumulates every row
            # in FP32. Separate BF16 head/token sums introduce extra roundings.
            product = ttnn.multiply(dy, x, fast_and_approximate_mode=False)
            output = ttnn.empty((32, ctx.shape[-1]), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                 device=x.device(), memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ctx.program(ttnn.reshape(product, ctx.packed_shape), output)
            dw = ttnn.reshape(ttnn.slice(output, (0,0), (1,ctx.shape[-1])), ctx.weight_shape)
        return dx, dw


class PreciseShift(ttml.autograd.Function):
    """BF16 broadcast shift with a single FP32 row sum for its adjoint."""
    @staticmethod
    def forward(ctx, x, shift, programs):
        value, bias = [tensor.get_value(ttml.autograd.PreferredPrecision.NATIVE) for tensor in (x, shift)]
        assert value.dtype == bias.dtype == ttnn.bfloat16
        shape = tuple(value.shape)
        ctx.bias_shape = tuple(bias.shape)
        assert ctx.bias_shape == (1,1,1,shape[-1]) and shape[-2] % 32 == 0
        ctx.packed_shape = (shape[0]*shape[1]*shape[2], shape[3])
        ctx.program = programs[ctx.packed_shape]
        ctx.requires = (x.get_requires_grad(), shift.get_requires_grad())
        return ttnn.add(value, bias, fast_and_approximate_mode=False)

    @staticmethod
    def backward(ctx, dy):
        db = None
        if ctx.requires[1]:
            width = ctx.packed_shape[-1]
            output = ttnn.empty((32,width), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                 device=dy.device(), memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ctx.program(ttnn.reshape(dy, ctx.packed_shape), output)
            db = ttnn.reshape(ttnn.slice(output, (0,0), (1,width)), ctx.bias_shape)
        return dy if ctx.requires[0] else None, db


class Float32MSE(ttml.autograd.Function):
    """FP32 loss accumulation, with the gradient cast to the prediction dtype."""
    @staticmethod
    def forward(ctx, prediction, target, programs):
        a = prediction.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        b = target.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        assert list(a.shape) == list(b.shape) == [1, 1, 24, 20]
        ctx.dtype = a.dtype
        ctx.target_dtype = b.dtype
        ctx.target_grad = target.get_requires_grad()
        values = [ttnn.reshape(ttnn.pad(ttnn.typecast(v, ttnn.float32),
                  [(0, 0), (0, 0), (0, 8), (0, 12)], value=0.0), (32, 32)) for v in (a, b)]
        ctx.save_for_backward(*values)
        ctx.programs = programs
        out = ttnn.empty((32, 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                         device=a.device(), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        programs['forward'](*values, out)
        return ttnn.reshape(ttnn.slice(out, (0, 0), (1, 1)), (1, 1, 1, 1))

    @staticmethod
    def backward(ctx, dy):
        a, b = ctx.saved_tensors
        seed = ttnn.reshape(ttnn.pad(ttnn.typecast(dy, ttnn.float32),
               [(0, 0), (0, 0), (0, 31), (0, 31)], value=0.0), (32, 32))
        out = ttnn.empty((32, 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                         device=a.device(), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ctx.programs['backward'](a, b, seed, out)
        grad = ttnn.reshape(ttnn.slice(out, (0, 0), (24, 20)), (1, 1, 24, 20))
        target_grad = ttnn.typecast(ttnn.neg(grad), ctx.target_dtype) if ctx.target_grad else None
        return ttnn.typecast(grad, ctx.dtype), target_grad
