"""FP32 vision projections, norm/gain and FFN adjoints in resident programs."""
import struct

import ttnn
import ttml

from tenstorrent.resident_program import ProgramSequence,dispatch_program
from tenstorrent.resident_expert import linear_forward,linear_backward,copy_rectangle
from tenstorrent.split_matmul import matmul
from tenstorrent.fused_weight_gradient import weight_gradient


class VisionLinear(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,x,weight,bias,programs):
        values=[p.get_value(ttml.autograd.PreferredPrecision.NATIVE) for p in [x,weight]]
        assert values[0].dtype==ttnn.float32 and values[1].dtype in (ttnn.bfloat16,ttnn.float32)
        values[1]=ttnn.typecast(values[1],ttnn.float32)
        vector=bias.get_value(ttml.autograd.PreferredPrecision.NATIVE) if bias is not None else None
        if vector is not None:vector=ttnn.typecast(vector,ttnn.float32)
        sequence=ProgramSequence()
        output,ctx.saved=linear_forward(*values,vector,sequence)
        ctx.has_bias=bias is not None;ctx.programs=programs
        dispatch_program(sequence.tensors,sequence.phases,programs)
        return output

    @staticmethod
    def backward(ctx,dy):
        sequence=ProgramSequence()
        gradients=linear_backward(ctx.saved,dy,sequence)
        dispatch_program(sequence.tensors,sequence.phases,ctx.programs)
        return gradients if ctx.has_bias else gradients[:2]


class VisionNorm(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,x,gain,epsilon,programs):
        x,gain=[p.get_value(ttml.autograd.PreferredPrecision.NATIVE) for p in [x,gain]]
        assert x.dtype==gain.dtype==ttnn.float32 and tuple(x.shape)[:2]==(1,1)
        m,n=tuple(x.shape)[-2:]
        assert m%32==n%32==0 and tuple(gain.shape)==(1,1,1,n)
        bits=struct.unpack('<I',struct.pack('<f',epsilon))[0]
        normal,output=ttnn.empty_like(x),ttnn.empty_like(x)
        dispatch_program([x,gain,normal,output],
            [[7,0,0,2,m,n,bits,0,0,1,1,1,0],[9,2,1,3,m,n,0,0,0,1,1,1,0]],programs)
        ctx.save_for_backward(x,gain,normal)
        ctx.epsilon=bits;ctx.programs=programs
        return output

    @staticmethod
    def backward(ctx,dy):
        x,gain,normal=ctx.saved_tensors
        m,n=tuple(x.shape)[-2:]
        dx,scaled,product=[ttnn.empty_like(x) for _ in range(3)]
        dg=ttnn.empty_like(gain)
        dispatch_program([x,gain,normal,dy,dx,scaled,product,dg],
            [[9,3,1,5,m,n,0,0,0,1,1,1,0],[8,0,5,4,m,n,ctx.epsilon,0,0,1,1,1,0],
             [14,3,2,6,m,n,0,0,0,1,1,1,0],[12,6,6,7,m,n,0,0,0,1,1,1,0]],ctx.programs)
        return dx,dg


class VisionSwiGLU(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,gate,up,programs):
        gate,up=[p.get_value(ttml.autograd.PreferredPrecision.NATIVE) for p in [gate,up]]
        assert gate.dtype==up.dtype==ttnn.float32 and tuple(gate.shape)==tuple(up.shape)
        m,n=tuple(gate.shape)[-2:]
        ctx.dimensions=(32*((m+31)//32),32*((n+31)//32));ctx.programs=programs
        output=ttnn.empty_like(gate)
        dispatch_program([gate,up,output],[[4,0,1,2,*ctx.dimensions,0,0,0,1,1,1,0]],programs)
        ctx.save_for_backward(gate,up)
        return output

    @staticmethod
    def backward(ctx,dy):
        gate,up=ctx.saved_tensors
        dg,du=ttnn.empty_like(gate),ttnn.empty_like(up)
        dispatch_program([gate,up,dy,dg,du],[[5,0,1,3,*ctx.dimensions,0,0,0,1,1,1,0,2,4]],ctx.programs)
        return dg,du


class VisionAdd(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,x,residual,programs):
        a,b=[p.get_value(ttml.autograd.PreferredPrecision.NATIVE) for p in [x,residual]]
        assert a.dtype==b.dtype==ttnn.float32 and tuple(a.shape)==tuple(b.shape)
        m,n=tuple(a.shape)[-2:]
        assert m%32==n%32==0
        output=ttnn.empty_like(a)
        dispatch_program([a,b,output],[[6,0,1,2,m,n,0,0,0,1,1,1,0]],programs)
        return output

    @staticmethod
    def backward(ctx,dy):return dy,dy


class VisionGELU(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,x):
        value=x.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        assert value.dtype in (ttnn.float32,ttnn.bfloat16)
        ctx.input_dtype=value.dtype
        value=ttnn.typecast(value,ttnn.float32)
        ctx.save_for_backward(value)
        output=ttnn.gelu(value,variant=ttnn.GeluVariant.Accurate)
        return ttnn.typecast(output,ctx.input_dtype)

    @staticmethod
    def backward(ctx,dy):
        value,=ctx.saved_tensors
        dy=ttnn.typecast(dy,ttnn.float32)
        # The SDK's "Accurate" backward still saturates at x >= 3.1719,
        # a BF16 threshold. Preserve the FP32 CDF + x*PDF derivative.
        cdf=ttnn.multiply(ttnn.add(ttnn.erf(ttnn.multiply(value,0.7071067811865476),
            fast_and_approximate_mode=False),1.0),0.5)
        pdf=ttnn.multiply(ttnn.exp(ttnn.multiply(ttnn.multiply(value,value),-0.5),
            fast_and_approximate_mode=False),0.3989422804014327)
        return ttnn.typecast(ttnn.multiply(dy,ttnn.add(cdf,ttnn.multiply(value,pdf))),ctx.input_dtype)


class MatrixWeightGradient(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,x,weight,bias,programs):
        return VisionLinear.forward(ctx,x,weight,bias,programs)

    @staticmethod
    def backward(ctx,dy):
        x,weight,bias=ctx.saved
        m,k=tuple(x.shape)[-2:];n=weight.shape[-2]
        assert k%32==n%32==0 and dy.dtype==ttnn.float32
        padded_rows=32*((m+31)//32)
        sequence=ProgramSequence()
        rows,width=tuple(dy.shape)[-2:]
        seed=copy_rectangle(dy,rows,width,sequence) if rows%32 or width%32 else dy
        dx=ttnn.empty_like(x)
        sequence.append([seed,weight,dx],[[0,0,1,2,m,k,n,0,1,1,1,1,2]])
        if m!=padded_rows:dx=copy_rectangle(dx,m,k,sequence)
        db=None
        if bias is not None:
            db=ttnn.empty_like(bias)
            sequence.append([seed,db],[[12,0,0,1,padded_rows,n,0,0,0,1,1,1,2]])
        dispatch_program(sequence.tensors,sequence.phases,ctx.programs)
        if n!=k:
            dw=weight_gradient(x,seed)
        else:
            # The supported square Qwen projections benchmark faster with
            # the qualified six-matmul path; KV/MLP use one fused program.
            if m!=padded_rows:
                padding=[(0,0),(0,0),(0,padded_rows-m),(0,0)]
                seed=ttnn.pad(seed,padding,value=0.0)
                x=ttnn.pad(x,padding,value=0.0)
            dw=matmul(ttnn.transpose(seed,-1,-2),x)
        return (dx,dw,db) if ctx.has_bias else (dx,dw)

