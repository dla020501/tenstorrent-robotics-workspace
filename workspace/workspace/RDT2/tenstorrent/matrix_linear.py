"""Native FP32 decoder projection/VJP with bilateral high-component products."""
import ttnn
import ttml
from tenstorrent.split_high_product import matmul
from tenstorrent.staged_bilateral_matmul import matmul as staged_matmul
from tenstorrent.resident_expert import linear_forward
from tenstorrent.resident_program import ProgramSequence,dispatch_program


class MatrixLinear(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,x,weight,bias,programs):
        value=x.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        matrix=weight.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        assert value.dtype==ttnn.float32 and matrix.dtype in (ttnn.float32,ttnn.bfloat16)
        assert value.shape[-2]%32==value.shape[-1]%32==matrix.shape[-2]%32==0
        output=matmul(value,ttnn.transpose(matrix,-1,-2))
        if bias is not None:
            vector=ttnn.typecast(bias.get_value(ttml.autograd.PreferredPrecision.NATIVE),ttnn.float32)
            output=ttnn.add(output,vector)
        ctx.save_for_backward(value,matrix);ctx.has_bias=bias is not None;ctx.programs=programs
        return output

    @staticmethod
    def backward(ctx,dy):
        value,matrix=ctx.saved_tensors;assert dy.dtype==ttnn.float32
        dx=matmul(dy,matrix)
        # Fixed Qwen MLP geometries benefit from one prepared-operand program.
        # Forward/dx use BF16 weights and benchmark faster on the existing path.
        if {dy.shape[-1],value.shape[-1]}=={3584,18944}:
            dw=staged_matmul(dy,value,True,False)
        else:dw=matmul(ttnn.transpose(dy,-1,-2),value)
        if not ctx.has_bias:return dx,dw
        ones=ttnn.ones((1,1,1,dy.shape[-2]),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=dy.device())
        sequence=ProgramSequence()
        db,_=linear_forward(ones,ttnn.transpose(dy,-1,-2),None,sequence)
        dispatch_program(sequence.tensors,sequence.phases,ctx.programs)
        return dx,dw,db
