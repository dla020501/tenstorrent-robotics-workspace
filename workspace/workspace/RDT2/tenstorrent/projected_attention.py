"""Resident FM projections, head normalization, GQA and all parameter VJPs.

At 32 query tokens the dense/head tiled layouts coincide. KV subranges use
logical tile offsets in TensorAccessor, rather than adding interleaved DRAM
buffer addresses. No activation copies or head permutations run on the host.
"""
import ttnn
import ttml

from tenstorrent.resident_program import dispatch_program


class ProjectedSelfAttention(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,x,wq,wkv,qgain,kgain,wo,mask,programs):
        t=[p.get_value(ttml.autograd.PreferredPrecision.NATIVE) for p in [x,wq,wkv,qgain,kgain,wo,mask]]
        assert t[0].dtype in (ttnn.bfloat16,ttnn.float32) and all(p.dtype==t[0].dtype for p in t)
        assert tuple(t[0].shape)==(1,1,32,1024)
        assert all(tuple(p.shape)==(1,1,1024,1024) for p in [t[1],t[2],t[5]])
        assert tuple(t[3].shape)==tuple(t[4].shape)==(1,1,1,128)
        assert tuple(t[6].shape)==(1,1,32,32)
        t += [ttnn.empty((1,h,32,n),dtype=ttnn.float32 if i in (13,14) else t[0].dtype,
            layout=ttnn.TILE_LAYOUT,device=t[0].device()) for i,h,n in
            [(7,8,128),(8,8,128),(9,8,128),(10,8,128),(11,4,128),
             (12,4,128),(13,8,32),(14,8,32),(15,8,128),(16,1,1024)]]
        phases=[
            [0,0,1,7,32,1024,1024,0,0,1,1,1,2],
            [0,0,2,8,32,1024,1024,0,0,1,1,1,2],
            [7,7,7,9,32,128,0,0,0,8,1,1,2],
            [9,9,3,10,32,128,0,0,0,8,1,1,1],
            [7,8,8,11,32,128,0,0,0,4,1,1,2],
            [9,11,4,12,32,128,0,0,0,4,1,1,1],
            [0,10,12,13,32,32,128,0,0,8,8,4,0],
            [1,13,6,14,32,32,0,0,0,8,8,1,0],
            [0,14,8,15,32,128,32,0,1,8,8,4,1,0,16,0],
            [0,15,5,16,32,1024,1024,0,0,1,1,1,2]]
        dispatch_program(t,phases,programs)
        ctx.save_for_backward(*t)
        ctx.programs=programs
        return t[16]

    @staticmethod
    def backward(ctx,dy):
        t=list(ctx.saved_tensors)
        t += [dy,*[ttnn.empty_like(t[i]) for i in
            [15,5,14,14,10,10,10,12,8,9,3,9,7,11,4,11,0,1,0,2,0]]]
        phases=[
            [0,17,5,18,32,1024,1024,0,1,1,1,1,2],
            [0,17,15,19,1024,1024,32,1,1,1,1,1,2],
            [0,18,8,20,32,32,128,0,0,8,8,4,0,0,16,0],
            [2,14,20,21,32,32,0,0,0,8,8,8,0],
            [0,21,12,22,32,128,32,0,1,8,8,4,1],
            [0,21,10,23,32,128,32,1,1,8,8,8,1],
            [3,23,23,25,32,128,0,0,0,4,8,8,1],
            [0,14,18,24,32,128,32,1,1,8,8,8,1],
            [3,24,24,26,32,128,0,0,0,4,8,8,1,0,0,16],
            [14,22,9,27,32,128,0,0,0,8,1,1,1],
            [12,27,27,28,32,128,0,0,0,8,1,1,2],
            [9,22,3,29,32,128,0,0,0,8,1,1,1],
            [8,7,29,30,32,128,0,0,0,8,1,1,2],
            [14,25,11,31,32,128,0,0,0,4,1,1,1],
            [12,31,31,32,32,128,0,0,0,4,1,1,2],
            [9,25,4,33,32,128,0,0,0,4,1,1,1],
            [8,8,33,26,32,128,0,0,0,4,1,1,2],
            [0,30,1,34,32,1024,1024,0,1,1,1,1,2],
            [0,30,0,35,1024,1024,32,1,1,1,1,1,2],
            [0,26,2,36,32,1024,1024,0,1,1,1,1,2],
            [0,26,0,37,1024,1024,32,1,1,1,1,1,2],
            [6,34,36,38,32,1024,0,0,0,1,1,1,1]]
        dispatch_program(t,phases,ctx.programs)
        return *(t[i] for i in [38,35,37,28,32,19]),None


class ProjectedCrossAttention(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,x,wq,qgain,wo,key,value,mask,programs):
        t=[p.get_value(ttml.autograd.PreferredPrecision.NATIVE) for p in [x,wq,qgain,wo,key,value,mask]]
        assert t[0].dtype in (ttnn.bfloat16,ttnn.float32) and all(p.dtype==t[0].dtype for p in t)
        assert tuple(t[0].shape)==(1,1,32,1024)
        assert tuple(t[1].shape)==tuple(t[3].shape)==(1,1,1024,1024)
        assert tuple(t[2].shape)==(1,1,1,128)
        length=t[4].shape[-2]
        assert length in (32,416,448) and tuple(t[4].shape)==tuple(t[5].shape)==(1,4,length,128)
        assert tuple(t[6].shape)==(1,1,32,length)
        t += [ttnn.empty((1,h,32,n),dtype=ttnn.float32 if i in (10,11) else t[0].dtype,
            layout=ttnn.TILE_LAYOUT,device=t[0].device()) for i,h,n in
            [(7,8,128),(8,8,128),(9,8,128),(10,8,length),(11,8,length),(12,8,128),(13,1,1024)]]
        phases=[
            [0,0,1,7,32,1024,1024,0,0,1,1,1,2],
            [7,7,7,8,32,128,0,0,0,8,1,1,2],
            [9,8,2,9,32,128,0,0,0,8,1,1,1],
            [0,9,4,10,32,length,128,0,0,8,8,4,0],
            [1,10,6,11,32,length,0,0,0,8,8,1,0],
            [0,11,5,12,32,128,length,0,1,8,8,4,1],
            [0,12,3,13,32,1024,1024,0,0,1,1,1,2]]
        dispatch_program(t,phases,programs)
        ctx.save_for_backward(*t)
        ctx.programs=programs
        ctx.requires=(key.get_requires_grad(),value.get_requires_grad())
        return t[13]

    @staticmethod
    def backward(ctx,dy):
        t=list(ctx.saved_tensors)
        length=t[4].shape[-2]
        t += [dy,*[ttnn.empty_like(t[i]) for i in [12,3,11,11,9,8,2,8,7,0,1]]]
        t += [ttnn.empty((1,8,length,128),dtype=dy.dtype,layout=ttnn.TILE_LAYOUT,device=dy.device())
              if needed else t[4] for needed in ctx.requires]
        t += [ttnn.empty_like(t[4]) if needed else t[4] for needed in ctx.requires]
        phases=[
            [0,14,3,15,32,1024,1024,0,1,1,1,1,2],
            [0,14,12,16,1024,1024,32,1,1,1,1,1,2],
            [0,15,5,17,32,length,128,0,0,8,8,4,0],
            [2,11,17,18,32,length,0,0,0,8,8,8,0],
            [0,18,4,19,32,128,length,0,1,8,8,4,1],
            [14,19,8,20,32,128,0,0,0,8,1,1,1],
            [12,20,20,21,32,128,0,0,0,8,1,1,2],
            [9,19,2,22,32,128,0,0,0,8,1,1,1],
            [8,7,22,23,32,128,0,0,0,8,1,1,2],
            [0,23,1,24,32,1024,1024,0,1,1,1,1,2],
            [0,23,0,25,1024,1024,32,1,1,1,1,1,2]]
        if ctx.requires[0]:phases += [[0,18,9,26,length,128,32,1,1,8,8,8,1],
                                     [3,26,26,28,length,128,0,0,0,4,8,8,1]]
        if ctx.requires[1]:phases += [[0,11,15,27,length,128,32,1,1,8,8,8,1],
                                     [3,27,27,29,length,128,0,0,0,4,8,8,1]]
        dispatch_program(t,phases,ctx.programs)
        return t[24],t[25],t[21],t[16],t[28] if ctx.requires[0] else None,t[29] if ctx.requires[1] else None,None
