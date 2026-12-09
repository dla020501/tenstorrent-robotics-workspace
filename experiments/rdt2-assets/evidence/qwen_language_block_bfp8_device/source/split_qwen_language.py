"""Experimental matrix-core projections in an otherwise unchanged FP32 Qwen.

The complete matrix-core projection experiment remains separate from the
production backend, which accelerates decoder weight gradients only.
"""
import ttnn
import ttml
from tenstorrent.split_matmul import matmul
from tenstorrent.split_high_product import matmul as high_matmul
from tenstorrent.ttml_qwen_language import TTMLQwenLanguage
from tenstorrent.resident_expert import linear_forward,copy_rectangle
from tenstorrent.resident_program import ProgramSequence,dispatch_program
from tenstorrent.vision_fp32 import VisionLinear,MatrixWeightGradient


class SplitLinear(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,x,weight,bias,programs,product=matmul):
        value=x.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        matrix=weight.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        assert value.dtype==ttnn.float32
        output=product(value,ttnn.transpose(matrix,-1,-2))
        if bias is not None:
            vector=ttnn.typecast(bias.get_value(ttml.autograd.PreferredPrecision.NATIVE),ttnn.float32)
            output=ttnn.add(output,vector)
        ctx.save_for_backward(value,matrix);ctx.has_bias=bias is not None;ctx.programs=programs;ctx.product=product
        return output

    @staticmethod
    def backward(ctx,dy):
        value,matrix=ctx.saved_tensors;assert dy.dtype==ttnn.float32
        dx=ctx.product(dy,matrix)
        dw=ctx.product(ttnn.transpose(dy,-1,-2),value)
        if not ctx.has_bias:return dx,dw
        ones=ttnn.ones((1,1,1,dy.shape[-2]),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=dy.device())
        sequence=ProgramSequence()
        db,_=linear_forward(ones,ttnn.transpose(dy,-1,-2),None,sequence)
        dispatch_program(sequence.tensors,sequence.phases,ctx.programs)
        return dx,dw,db


class SplitQwenLanguage(TTMLQwenLanguage):
    def linear(self,x,prefix):
        assert self.compute_dtype==ttnn.float32 and self.adapters is None
        bias=self.parameters[prefix+'.bias'] if prefix+'.bias' in self.parameters else None
        return SplitLinear.apply(x,self.parameters[prefix+'.weight'],bias,self.fp32_programs)


class HighProductQwenLanguage(TTMLQwenLanguage):
    def linear(self,x,prefix):
        assert self.compute_dtype==ttnn.float32 and self.adapters is None
        # The full-vocabulary head has a short, non-tile-aligned supervised
        # contraction and retains its independently qualified resident VJP.
        if prefix=='lm_head':return super().linear(x,prefix)
        bias=self.parameters[prefix+'.bias'] if prefix+'.bias' in self.parameters else None
        return SplitLinear.apply(x,self.parameters[prefix+'.weight'],bias,self.fp32_programs,high_matmul)


class WeightGradientQwenLanguage(TTMLQwenLanguage):
    def linear(self,x,prefix):
        assert self.compute_dtype==ttnn.float32 and self.adapters is None
        # The full-vocabulary head has a short K reduction and a 2.18GB dW.
        # Retain its qualified resident path; accelerate decoder projections.
        if prefix=='lm_head':return super().linear(x,prefix)
        bias=self.parameters[prefix+'.bias'] if prefix+'.bias' in self.parameters else None
        return MatrixWeightGradient.apply(x,self.parameters[prefix+'.weight'],bias,self.fp32_programs)


class ResidentQwenLanguage(TTMLQwenLanguage):
    """Preserve the original FP32 projection backend for controlled checks."""
    def linear(self,x,prefix):
        if self.compute_dtype!=ttnn.float32:return super().linear(x,prefix)
        assert self.adapters is None
        bias=self.parameters[prefix+'.bias'] if prefix+'.bias' in self.parameters else None
        return VisionLinear.apply(x,self.parameters[prefix+'.weight'],bias,self.fp32_programs)
