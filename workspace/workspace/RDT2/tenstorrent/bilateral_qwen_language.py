"""Experimental decoder using one native program per bilateral matrix product."""
import ttnn
import ttml
from tenstorrent.bilateral_matmul import matmul
from tenstorrent.resident_expert import linear_forward
from tenstorrent.resident_program import ProgramSequence,dispatch_program
from tenstorrent.ttml_qwen_language import TTMLQwenLanguage


class FusedBilateralLinear(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,x,weight,bias,programs,product=matmul):
        value=x.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        matrix=weight.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        assert value.dtype==ttnn.float32
        output=product(value,matrix,False,True)
        if bias is not None:
            output=ttnn.add(output,ttnn.typecast(bias.get_value(ttml.autograd.PreferredPrecision.NATIVE),ttnn.float32))
        ctx.save_for_backward(value,matrix);ctx.has_bias=bias is not None;ctx.programs=programs;ctx.product=product
        return output

    @staticmethod
    def backward(ctx,dy):
        value,matrix=ctx.saved_tensors;assert dy.dtype==ttnn.float32
        dx=ctx.product(dy,matrix);dw=ctx.product(dy,value,True,False)
        if not ctx.has_bias:return dx,dw
        ones=ttnn.ones((1,1,1,dy.shape[-2]),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=dy.device())
        sequence=ProgramSequence();db,_=linear_forward(ones,ttnn.transpose(dy,-1,-2),None,sequence)
        dispatch_program(sequence.tensors,sequence.phases,ctx.programs)
        return dx,dw,db


class FusedBilateralQwenLanguage(TTMLQwenLanguage):
    def linear(self,x,prefix):
        assert self.compute_dtype==ttnn.float32 and self.adapters is None
        if prefix=='lm_head':return super().linear(x,prefix)
        bias=self.parameters[prefix+'.bias'] if prefix+'.bias' in self.parameters else None
        return FusedBilateralLinear.apply(x,self.parameters[prefix+'.weight'],bias,self.fp32_programs)
