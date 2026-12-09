"""Experimental FP32 matrix-core vision projections, with logical-tail masking."""
import ttnn
import ttml
from tenstorrent.staged_bilateral_matmul import matmul
from tenstorrent.resident_expert import linear_forward
from tenstorrent.resident_program import ProgramSequence,dispatch_program
from tenstorrent.ttml_qwen_vision import TTMLQwenVision


class StagedVisionLinear(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,x,weight,bias,programs):
        values=[p.get_value(ttml.autograd.PreferredPrecision.NATIVE) for p in [x,weight]]
        assert all(v.dtype==ttnn.float32 and tuple(v.shape)[:2]==(1,1) for v in values)
        ctx.shapes=[tuple(v.shape) for v in values];ctx.programs=programs;ctx.has_bias=bias is not None
        padded=[]
        for value in values:
            m,n=tuple(value.shape)[-2:];mr,nr=(-m)%32,(-n)%32
            padded.append(ttnn.pad(value,[(0,0),(0,0),(0,mr),(0,nr)],value=0.0) if mr or nr else value)
        ctx.save_for_backward(*padded)
        output=matmul(*padded,False,True)
        shape=(1,1,ctx.shapes[0][-2],ctx.shapes[1][-2])
        if tuple(output.shape)!=shape:output=ttnn.slice(output,(0,0,0,0),shape)
        if bias is not None:output=ttnn.add(output,bias.get_value(ttml.autograd.PreferredPrecision.NATIVE))
        return output

    @staticmethod
    def backward(ctx,dy):
        x,weight=ctx.saved_tensors;assert dy.dtype==ttnn.float32
        m,n=tuple(dy.shape)[-2:];mr,nr=(-m)%32,(-n)%32
        seed=ttnn.pad(dy,[(0,0),(0,0),(0,mr),(0,nr)],value=0.0) if mr or nr else dy
        dx=matmul(seed,weight);dw=matmul(seed,x,True,False)
        if tuple(dx.shape)!=ctx.shapes[0]:dx=ttnn.slice(dx,(0,0,0,0),ctx.shapes[0])
        if tuple(dw.shape)!=ctx.shapes[1]:dw=ttnn.slice(dw,(0,0,0,0),ctx.shapes[1])
        if not ctx.has_bias:return dx,dw
        ones=ttnn.ones((1,1,1,m),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=dy.device())
        sequence=ProgramSequence();db,_=linear_forward(ones,ttnn.transpose(dy,-1,-2),None,sequence)
        dispatch_program(sequence.tensors,sequence.phases,ctx.programs)
        return dx,dw,db


class StagedQwenVision(TTMLQwenVision):
    def linear(self,x,prefix):
        assert self.dtype==ttnn.float32 and self.adapters is None
        bias=self.parameters[prefix+'.bias'] if prefix+'.bias' in self.parameters else None
        return StagedVisionLinear.apply(x,self.parameters[prefix+'.weight'],bias,self.fp32_programs)
