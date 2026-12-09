"""Resident FM GQA with FP32 scores/probabilities and native BF16 boundaries.

Forward and the requested Q/K/V adjoints each dispatch once. Device readers
expand BF16 bit representations, map repeated heads, and read transposes;
no input casts, head copies or tensor arithmetic run on the host.
"""
import ttnn
import ttml
from tenstorrent.resident_program import dispatch_program


class PersistentAttention(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,query,key,value,mask,programs):
        q,k,v,m=[t.get_value(ttml.autograd.PreferredPrecision.NATIVE) for t in [query,key,value,mask]]
        assert all(t.dtype==ttnn.bfloat16 for t in [q,k,v,m])
        length=k.shape[-2]
        assert tuple(q.shape)==(1,8,32,128) and length in (32,416,448)
        assert tuple(k.shape)==tuple(v.shape)==(1,4,length,128)
        assert tuple(m.shape)==(1,1,32,length)
        probability,score=[ttnn.empty((1,8,32,length),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=q.device()) for _ in range(2)]
        output=ttnn.empty_like(q)
        # op, lhs, rhs, output, M,N,K, lhs_T,rhs_T,heads,lhs_groups,rhs_groups,BF16_output.
        phases=[[0,0,1,5,32,length,128,0,0,8,8,4,0],
                [1,5,3,4,32,length,0,0,0,8,8,1,0],
                [0,4,2,6,32,128,length,0,1,8,8,4,1]]
        dispatch_program([q,k,v,m,probability,score,output],phases,programs)
        ctx.save_for_backward(q,k,v,probability)
        ctx.programs=programs
        ctx.requires=tuple(t.get_requires_grad() for t in [query,key,value])
        return output

    @staticmethod
    def backward(ctx,dy):
        q,k,v,probability=ctx.saved_tensors
        length=k.shape[-2]
        dp,ds=[ttnn.empty_like(probability) for _ in range(2)]
        dq=ttnn.empty_like(q) if ctx.requires[0] else q
        dk_head=ttnn.empty((1,8,length,128),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=q.device()) if ctx.requires[1] else k
        dv_head=ttnn.empty((1,8,length,128),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=q.device()) if ctx.requires[2] else v
        dk=ttnn.empty_like(k) if ctx.requires[1] else k
        dv=ttnn.empty_like(v) if ctx.requires[2] else v
        phases=[[0,4,2,5,32,length,128,0,0,8,8,4,0],
                [2,3,5,6,32,length,0,0,0,8,8,8,0]]
        if ctx.requires[0]:
            phases.append([0,6,1,7,32,128,length,0,1,8,8,4,1])
        if ctx.requires[1]:
            phases.extend([[0,6,0,8,length,128,32,1,1,8,8,8,1],
                           [3,8,8,10,length,128,0,0,0,4,8,8,1]])
        if ctx.requires[2]:
            phases.extend([[0,3,4,9,length,128,32,1,1,8,8,8,1],
                           [3,9,9,11,length,128,0,0,0,4,8,8,1]])
        dispatch_program([q,k,v,probability,dy,dp,ds,dq,dk_head,dv_head,dk,dv],phases,ctx.programs)
        return *(grad if needed else None for grad,needed in zip([dq,dk,dv],ctx.requires)),None
