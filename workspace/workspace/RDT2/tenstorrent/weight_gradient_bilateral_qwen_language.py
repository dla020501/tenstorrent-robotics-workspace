"""Experimental large MLP weight-VJP fusion; production forward/dx preserved."""
import ttnn
from tenstorrent.matrix_linear import MatrixLinear
from tenstorrent.split_high_product import matmul
from tenstorrent.staged_bilateral_matmul import matmul as staged_matmul
from tenstorrent.resident_expert import linear_forward
from tenstorrent.resident_program import ProgramSequence,dispatch_program
from tenstorrent.ttml_qwen_language import TTMLQwenLanguage


class WeightGradientLinear(MatrixLinear):
    @staticmethod
    def backward(ctx,dy):
        value,matrix=ctx.saved_tensors;assert dy.dtype==ttnn.float32
        dx=matmul(dy,matrix)
        dw=staged_matmul(dy,value,True,False)
        if not ctx.has_bias:return dx,dw
        ones=ttnn.ones((1,1,1,dy.shape[-2]),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=dy.device())
        sequence=ProgramSequence();db,_=linear_forward(ones,ttnn.transpose(dy,-1,-2),None,sequence)
        dispatch_program(sequence.tensors,sequence.phases,ctx.programs)
        return dx,dw,db


class WeightGradientBilateralQwenLanguage(TTMLQwenLanguage):
    def linear(self,x,prefix):
        assert self.compute_dtype==ttnn.float32 and self.adapters is None
        if not any(prefix.endswith('.mlp.'+name) for name in ['gate_proj','up_proj','down_proj']):
            return super().linear(x,prefix)
        bias=self.parameters[prefix+'.bias'] if prefix+'.bias' in self.parameters else None
        return WeightGradientLinear.apply(x,self.parameters[prefix+'.weight'],bias,self.fp32_programs)
