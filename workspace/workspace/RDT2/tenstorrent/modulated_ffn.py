"""Resident RMS/gain/modulation/FFN/gated-residual forward and all adjoints."""
import ttnn
import ttml

from tenstorrent.resident_program import dispatch_program


class ModulatedFFN(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,x,weight,shift,scale,gate,w1,w3,w2,programs):
        tensors=[p.get_value(ttml.autograd.PreferredPrecision.NATIVE)
                 for p in [x,weight,shift,scale,gate,w1,w3,w2]]
        assert tensors[0].dtype in (ttnn.bfloat16,ttnn.float32) and all(p.dtype==tensors[0].dtype for p in tensors)
        assert tuple(tensors[0].shape)==(1,1,32,1024)
        assert all(tuple(p.shape)==(1,1,1,1024) for p in tensors[1:5])
        assert tuple(tensors[5].shape)==tuple(tensors[6].shape)==(1,1,2816,1024)
        assert tuple(tensors[7].shape)==(1,1,1024,2816)
        tensors += [ttnn.empty((1,1,rows,width),dtype=tensors[0].dtype,
            layout=ttnn.TILE_LAYOUT,device=tensors[0].device()) for rows,width in
            [(32,1024),(32,1024),(1,1024),(32,1024),(32,1024),
             (32,2816),(32,2816),(32,2816),(32,1024),(32,1024),(32,1024)]]
        phases=[
            [7,0,0,8,32,1024,0,0,0,1,1,1,2],
            [9,8,1,9,32,1024,0,0,0,1,1,1,1],
            [11,3,3,10,32,1024,0,0,0,1,1,1,1],
            [9,9,10,11,32,1024,0,0,0,1,1,1,1],
            [10,11,2,12,32,1024,0,0,0,1,1,1,1],
            [0,12,5,13,32,2816,1024,0,0,1,1,1,2],
            [0,12,6,14,32,2816,1024,0,0,1,1,1,2],
            [4,13,14,15,32,2816,0,0,0,1,1,1,1],
            [0,15,7,16,32,1024,2816,0,0,1,1,1,2],
            [9,16,4,17,32,1024,0,0,0,1,1,1,1],
            [6,0,17,18,32,1024,0,0,0,1,1,1,1]]
        dispatch_program(tensors,phases,programs)
        ctx.save_for_backward(*tensors)
        ctx.programs=programs
        return tensors[18]

    @staticmethod
    def backward(ctx,dy):
        tensors=list(ctx.saved_tensors)
        assert dy.dtype==tensors[0].dtype
        tensors += [dy,*[ttnn.empty_like(tensors[i]) for i in
            [16,16,4,15,7,13,14,5,6,12,12,12,2,9,3,9,8,1,8,0,0]]]
        phases=[
            [9,19,4,20,32,1024,0,0,0,1,1,1,1],
            [14,19,16,21,32,1024,0,0,0,1,1,1,1],
            [12,21,21,22,32,1024,0,0,0,1,1,1,2],
            [0,20,7,23,32,2816,1024,0,1,1,1,1,2],
            [0,20,15,24,1024,2816,32,1,1,1,1,1,2],
            [5,13,14,25,32,2816,0,0,0,1,1,1,2,23,26],
            [0,25,12,27,2816,1024,32,1,1,1,1,1,2],
            [0,26,12,28,2816,1024,32,1,1,1,1,1,2],
            [0,25,5,29,32,1024,2816,0,1,1,1,1,2],
            [0,26,6,30,32,1024,2816,0,1,1,1,1,2],
            [6,29,30,31,32,1024,0,0,0,1,1,1,1],
            [12,31,31,32,32,1024,0,0,0,1,1,1,2],
            [14,31,9,33,32,1024,0,0,0,1,1,1,1],
            [12,33,33,34,32,1024,0,0,0,1,1,1,2],
            [9,31,10,35,32,1024,0,0,0,1,1,1,1],
            [14,35,8,36,32,1024,0,0,0,1,1,1,1],
            [12,36,36,37,32,1024,0,0,0,1,1,1,2],
            [9,35,1,38,32,1024,0,0,0,1,1,1,1],
            [8,0,38,39,32,1024,0,0,0,1,1,1,2],
            [6,19,39,40,32,1024,0,0,0,1,1,1,1]]
        dispatch_program(tensors,phases,ctx.programs)
        return tuple(tensors[i] for i in [40,37,32,34,22,27,28,24])
