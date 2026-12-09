"""Native rank-8 LoRA, FP32 adapters and 0.1 dropout, BF16 frozen base.

Matches RDT2's default alpha/r=1 and BF16 autocast projection ordering.
Adapter parameters/optimizer states stay FP32; linear operands/adjoints
round to BF16 as in PyTorch autocast. Dropout masks are generated on device.
"""
import torch
import ttnn
import ttml

from tenstorrent.sfpu_linear import linear


class LoRAProjection(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,x,weight,bias,a,b,mask,dropout_scale):
        value,matrix,left,right = [p.get_value(ttml.autograd.PreferredPrecision.NATIVE) for p in [x,weight,a,b]]
        assert value.dtype == matrix.dtype == ttnn.bfloat16
        assert left.dtype == right.dtype == ttnn.float32 and mask.dtype == ttnn.bfloat16
        assert left.shape[-2] == right.shape[-1] == 8
        assert not weight.get_requires_grad() and (bias is None or not bias.get_requires_grad())
        ctx.has_bias = bias is not None
        ctx.input_grad = x.get_requires_grad()
        ctx.dropout_scale = dropout_scale
        vector = bias.get_value(ttml.autograd.PreferredPrecision.NATIVE) if bias is not None else None
        base = linear(value,matrix,vector)
        dropped = ttnn.multiply(ttnn.typecast(value,ttnn.float32),ttnn.typecast(mask,ttnn.float32),fast_and_approximate_mode=False)
        dropped = ttnn.typecast(ttnn.multiply(dropped,dropout_scale,fast_and_approximate_mode=False),ttnn.bfloat16)
        left,right = [ttnn.typecast(t,ttnn.bfloat16) for t in [left,right]]
        hidden = linear(dropped,left)
        update = linear(hidden,right)
        ctx.save_for_backward(matrix,left,right,mask,dropped,hidden)
        return ttnn.add(base,update,fast_and_approximate_mode=False)

    @staticmethod
    def backward(ctx,dy):
        matrix,a,b,mask,dropped,hidden = ctx.saved_tensors
        dh = linear(dy,ttnn.transpose(b,-1,-2))
        da = linear(ttnn.transpose(dh,-1,-2),ttnn.transpose(dropped,-1,-2))
        db = linear(ttnn.transpose(dy,-1,-2),ttnn.transpose(hidden,-1,-2))
        da,db = [ttnn.typecast(t,ttnn.float32) for t in [da,db]]
        dx = None
        if ctx.input_grad:
            adapter = ttnn.multiply(ttnn.typecast(linear(dh,ttnn.transpose(a,-1,-2)),ttnn.float32),
                ttnn.typecast(mask,ttnn.float32),fast_and_approximate_mode=False)
            adapter = ttnn.multiply(adapter,ctx.dropout_scale,fast_and_approximate_mode=False)
            base = linear(dy,ttnn.transpose(matrix,-1,-2))
            dx = ttnn.add(base,ttnn.typecast(adapter,ttnn.bfloat16),fast_and_approximate_mode=False)
        return (dx,None,None,da,db) if ctx.has_bias else (dx,None,da,db)


class LoraAdapters:
    def __init__(self,component,weights):
        for parameter in component.parameters.values():
            parameter.set_requires_grad(False)
        targets = {'q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'}
        prefixes = sorted(name.removesuffix('.weight') for name in component.original_shapes
                          if name.endswith('.weight') and name.split('.')[-2] in targets)
        assert set(weights) == {prefix+suffix for prefix in prefixes for suffix in ['.lora_A.weight','.lora_B.weight']}
        self.parameters = ttml.NamedParameters()
        self.indices = {prefix:i for i,prefix in enumerate(prefixes)}
        self.seed = 20261104
        self.training = True
        for name,value in weights.items():
            assert value.ndim == 2 and value.dtype == torch.float32
            tensor = ttml.autograd.Tensor.from_numpy(value.reshape(1,1,*value.shape).numpy(),ttnn.TILE_LAYOUT,ttnn.float32)
            tensor.set_requires_grad(True)
            self.parameters[name] = tensor
        self.rank = 8
        self.probability = 0.1

    def mask(self,value,prefix):
        # BF16 binary RNG mask is exact; apply the scale in FP32 afterwards.
        mask = ttnn.ones_like(value)
        if self.training:
            mask = ttnn.experimental.dropout(mask,probability=self.probability,scale=1.0,
                seed=self.seed+self.indices[prefix],use_per_device_seed=False)
        return mask,1/(1-self.probability) if self.training else 1.0
