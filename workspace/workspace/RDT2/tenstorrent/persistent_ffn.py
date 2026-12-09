"""One resident device program for the complete fixed-shape FM SwiGLU FFN.

Forward executes three projections and SwiGLU. Backward executes all six
matrix adjoints, SwiGLU VJP and input-gradient addition. DRAM phase buffers
preserve the qualified BF16 boundaries; no host tensor math is involved.
"""
import ttnn
import ttml
from tenstorrent.resident_program import dispatch_program


class PersistentFFN(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,x,w1,w3,w2,programs):
        values = [t.get_value(ttml.autograd.PreferredPrecision.NATIVE) for t in [x,w1,w3,w2]]
        width,hidden = values[0].shape[-1],values[1].shape[-2]
        assert tuple(values[0].shape) == (1,1,32,width) and width%32 == hidden%32 == 0
        assert tuple(values[1].shape) == tuple(values[2].shape) == (1,1,hidden,width)
        assert tuple(values[3].shape) == (1,1,width,hidden)
        gate,up,activation = [ttnn.empty((1,1,32,hidden),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,
                                       device=values[0].device()) for _ in range(3)]
        output = ttnn.empty_like(values[0])
        # Shared command schema: matrix/SwiGLU, tensor indices, dimensions,
        # transpose/head metadata, and explicit BF16 boundary mode.
        phases = [[0,0,1,4,32,hidden,width,0,0,1,1,1,2],
                  [0,0,2,5,32,hidden,width,0,0,1,1,1,2],
                  [4,4,5,6,32,hidden,0,0,0,1,1,1,1],
                  [0,6,3,7,32,width,hidden,0,0,1,1,1,2]]
        dispatch_program([*values,gate,up,activation,output],phases,programs)
        ctx.save_for_backward(*values,gate,up,activation)
        ctx.programs = programs
        return output

    @staticmethod
    def backward(ctx,dy):
        x,w1,w3,w2,gate,up,activation = ctx.saved_tensors
        width,hidden = x.shape[-1],w1.shape[-2]
        dh,dw2,dgate,dup,dw1,dw3,dxgate,dxup,dx = [ttnn.empty_like(t)
            for t in [activation,w2,gate,up,w1,w3,x,x,x]]
        phases = [[0,7,3,8,32,hidden,width,0,1,1,1,1,2],
                  [0,7,6,9,width,hidden,32,1,1,1,1,1,2],
                  [5,4,5,10,32,hidden,0,0,0,1,1,1,2,8,11],
                  [0,10,0,12,hidden,width,32,1,1,1,1,1,2],
                  [0,11,0,13,hidden,width,32,1,1,1,1,1,2],
                  [0,10,1,14,32,width,hidden,0,1,1,1,1,2],
                  [0,11,2,15,32,width,hidden,0,1,1,1,1,2],
                  [6,14,15,16,32,width,0,0,0,1,1,1,1]]
        dispatch_program([x,w1,w3,w2,gate,up,activation,dy,dh,dw2,dgate,dup,dw1,dw3,dxgate,dxup,dx],
                     phases,ctx.programs)
        return dx,dw1,dw3,dw2
