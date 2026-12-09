"""A complete fixed-shape RDT block in one forward and one backward program."""
import ttnn
import ttml
from ttml.autograd.function import FunctionContext

from tenstorrent.modulated_ffn import ModulatedFFN
from tenstorrent.projected_attention import ProjectedSelfAttention,ProjectedCrossAttention
from tenstorrent.resident_program import ProgramSequence,dispatch_program


def input_modulation(x,weight,shift,scale,sequence):
    t=[x,weight,shift,scale,*[ttnn.empty_like(p) for p in [x,x,scale,x,x]]]
    phases=[[7,0,0,4,32,1024,0,0,0,1,1,1,2],
            [9,4,1,5,32,1024,0,0,0,1,1,1,1],
            [11,3,3,6,32,1024,0,0,0,1,1,1,1],
            [9,5,6,7,32,1024,0,0,0,1,1,1,1],
            [10,7,2,8,32,1024,0,0,0,1,1,1,1]]
    sequence.append(t,phases)
    return t


def input_modulation_backward(saved,dy,skip,sequence):
    t=list(saved)+[dy,skip if skip is not None else dy,*[ttnn.empty_like(saved[i]) for i in [2,5,3,5,4,1,4,0,0]]]
    phases=[[12,9,9,11,32,1024,0,0,0,1,1,1,2],
            [14,9,5,12,32,1024,0,0,0,1,1,1,1],
            [12,12,12,13,32,1024,0,0,0,1,1,1,2],
            [9,9,6,14,32,1024,0,0,0,1,1,1,1],
            [14,14,4,15,32,1024,0,0,0,1,1,1,1],
            [12,15,15,16,32,1024,0,0,0,1,1,1,2],
            [9,14,1,17,32,1024,0,0,0,1,1,1,1],
            [8,0,17,18,32,1024,0,0,0,1,1,1,2],
            [6,10,18,19,32,1024,0,0,0,1,1,1,1]]
    if skip is None:phases.pop()
    sequence.append(t,phases)
    return t[19] if skip is not None else t[18],t[16],t[11],t[13]


def residual(x,branch,gate,sequence):
    t=[x,branch,gate,ttnn.empty_like(x),ttnn.empty_like(x)]
    sequence.append(t,[[9,1,2,3,32,1024,0,0,0,1,1,1,1],
                       [6,0,3,4,32,1024,0,0,0,1,1,1,1]])
    return t


def residual_backward(saved,dy,sequence):
    t=[dy,saved[1],saved[2],ttnn.empty_like(dy),ttnn.empty_like(dy),ttnn.empty_like(saved[2])]
    sequence.append(t,[[9,0,2,3,32,1024,0,0,0,1,1,1,1],
                       [14,0,1,4,32,1024,0,0,0,1,1,1,1],
                       [12,4,4,5,32,1024,0,0,0,1,1,1,2]])
    return t[3],t[5]


class ResidentBlock(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,x,condition,key,value,self_mask,cross_mask,*args):
        assert len(args)==18
        parameters=args[:16]
        ones,programs=args[16:]
        p=[q.get_value(ttml.autograd.PreferredPrecision.NATIVE) for q in parameters]
        c=condition.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        xv=x.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        assert tuple(c.shape)==(1,1,1,2048) and tuple(xv.shape)==(1,1,32,1024)
        assert tuple(p[0].shape)==(1,1,9216,2048) and tuple(p[1].shape)==(1,1,1,9216)
        assert tuple(ones.shape)==(1,1,32,2048) and ones.dtype==c.dtype
        device=c.device();sequence=ProgramSequence()
        clean,activated=[ttnn.empty((1,1,32,2048),dtype=c.dtype,layout=ttnn.TILE_LAYOUT,device=device) for _ in range(2)]
        linear=ttnn.empty((1,1,1,9216),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
        modulated=ttnn.empty((1,1,1,9216),dtype=c.dtype,layout=ttnn.TILE_LAYOUT,device=device)
        parts=[ttnn.empty((1,1,1,1024),dtype=c.dtype,layout=ttnn.TILE_LAYOUT,device=device) for _ in range(9)]
        tensors=[c,ones,p[0],p[1],clean,activated,linear,modulated,*parts]
        phases=[[13,0,0,4,32,2048,0,0,0,1,1,1,2],
                [4,4,1,5,32,2048,0,0,0,1,1,1,1],
                [0,5,2,6,1,9216,2048,0,0,1,1,1,0],
                [10,6,3,7,32,9216,0,0,0,1,1,1,2]]
        phases += [[13,7,7,8+i,32,1024,0,0,0,1,1,1,2,32*i,0,0] for i in range(9)]
        sequence.append(tensors,phases)
        self_input=input_modulation(xv,p[2],parts[0],parts[1],sequence)
        self_ctx=FunctionContext()
        branch=ProjectedSelfAttention.forward(self_ctx,ttml.autograd.create_tensor(self_input[-1],True),
            *parameters[3:8],self_mask,sequence)
        self_residual=residual(xv,branch,parts[2],sequence)
        cross_input=input_modulation(self_residual[-1],p[8],parts[3],parts[4],sequence)
        cross_ctx=FunctionContext()
        branch=ProjectedCrossAttention.forward(cross_ctx,ttml.autograd.create_tensor(cross_input[-1],True),
            *parameters[9:12],key,value,cross_mask,sequence)
        cross_residual=residual(self_residual[-1],branch,parts[5],sequence)
        ffn_ctx=FunctionContext()
        output=ModulatedFFN.forward(ffn_ctx,ttml.autograd.create_tensor(cross_residual[-1],True),parameters[12],
            *[ttml.autograd.create_tensor(part,True) for part in parts[6:9]],*parameters[13:16],sequence)
        assert len(sequence.phases)==55
        dispatch_program(sequence.tensors,sequence.phases,programs)
        ctx.stages=(self_ctx,cross_ctx,ffn_ctx)
        ctx.modulations=(self_input,cross_input)
        ctx.residuals=(self_residual,cross_residual)
        ctx.save_for_backward(c,clean,activated,p[0],p[1],ones)
        ctx.programs=programs
        return output

    @staticmethod
    def backward(ctx,dy):
        sequence=ProgramSequence()
        self_ctx,cross_ctx,ffn_ctx=ctx.stages
        for stage in ctx.stages:stage.programs=sequence
        ffn_grads=ModulatedFFN.backward(ffn_ctx,dy)
        cross_dy,cross_gate=residual_backward(ctx.residuals[1],ffn_grads[0],sequence)
        cross_grads=ProjectedCrossAttention.backward(cross_ctx,cross_dy)
        cross_input_grads=input_modulation_backward(ctx.modulations[1],cross_grads[0],ffn_grads[0],sequence)
        self_dy,self_gate=residual_backward(ctx.residuals[0],cross_input_grads[0],sequence)
        self_grads=ProjectedSelfAttention.backward(self_ctx,self_dy)
        self_input_grads=input_modulation_backward(ctx.modulations[0],self_grads[0],cross_input_grads[0],sequence)
        part_grads=[self_input_grads[2],self_input_grads[3],self_gate,
                    cross_input_grads[2],cross_input_grads[3],cross_gate,*ffn_grads[2:5]]
        c,clean,activated,weight,bias,ones=ctx.saved_tensors
        raw,dmod=ttnn.empty_like(bias),ttnn.empty_like(bias)
        sequence.append([raw],[])
        target=sequence.indices[(raw.buffer_address(),raw.dtype)]
        outputs={sequence.indices[(v.buffer_address(),v.dtype)]:32*i for i,v in enumerate(part_grads)}
        # These nine vectors have no consumers yet. Write their producers
        # directly into one arena, then clear its padded rows in one phase.
        redirected=0
        for phase in sequence.phases:
            assert not any(phase[i] in outputs for i in [1,2]+([13] if len(phase) in (15,18) else []))
            if phase[3] in outputs:
                offset=outputs[phase[3]];phase[3]=target
                if len(phase) in (13,15):phase += [0,0,offset]
                else:phase[-1] += offset
                redirected += 1
        assert redirected==9
        sequence.append([raw,dmod],[[13,0,0,1,32,9216,0,0,0,1,1,1,2]])
        dc,dsilu,unused=[ttnn.empty_like(q) for q in [c,c,activated]]
        dw=ttnn.empty_like(weight)
        t=[dmod,weight,activated,clean,ones,dc,dsilu,unused,dw]
        sequence.append(t,[[0,0,1,6,1,2048,9216,0,1,1,1,1,2],
                           [0,0,2,8,9216,2048,32,1,1,1,1,1,2],
                           [5,3,4,5,32,2048,0,0,0,1,1,1,2,6,7]])
        assert len(sequence.phases)==81+2*sum(cross_ctx.requires)
        dispatch_program(sequence.tensors,sequence.phases,ctx.programs)
        parameter_grads=[dw,dmod,self_input_grads[1],*self_grads[1:6],cross_input_grads[1],
                         *cross_grads[1:4],ffn_grads[1],*ffn_grads[5:8]]
        assert len(parameter_grads)==16
        return self_input_grads[0],dc,cross_grads[4],cross_grads[5],None,None,*parameter_grads


class ResidentBlockStack(ttml.autograd.Function):
    """All fourteen blocks in one instruction stream in each direction."""
    @staticmethod
    def forward(ctx,x,self_mask,cross_mask,ones,programs,trace,*inputs):
        assert len(inputs)==14*19
        sequence=ProgramSequence();stages=[]
        value=x.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        for i in range(14):
            condition,key,values,*parameters=inputs[19*i:19*(i+1)]
            stage=FunctionContext()
            value=ResidentBlock.forward(stage,ttml.autograd.create_tensor(value,True),condition,key,values,
                self_mask,cross_mask,*parameters,ones,sequence)
            stages.append(stage)
            # Diagnostic values alias the real intermediate buffers; only the
            # final result is an autograd output of this combined function.
            trace[f'block_{i}']=ttml.autograd.create_tensor(value,False)
        assert len(sequence.phases)==770
        dispatch_program(sequence.tensors,sequence.phases,programs)
        ctx.stages=stages;ctx.programs=programs
        return value

    @staticmethod
    def backward(ctx,dy):
        sequence=ProgramSequence();gradients=[None]*14
        for i in reversed(range(14)):
            stage=ctx.stages[i];stage.programs=sequence
            result=ResidentBlock.backward(stage,dy)
            dy=result[0]
            gradients[i]=[*result[1:4],*result[6:]]
        expected=sum(81+2*sum(stage.stages[1].requires) for stage in ctx.stages)
        assert len(sequence.phases)==expected
        dispatch_program(sequence.tensors,sequence.phases,ctx.programs)
        # Return the separate condition adjoints so ConditionFork keeps the
        # original final-layer -> block 13 -> ... -> block 0 BF16 sum order.
        return dy,None,None,*(gradient for group in gradients for gradient in group)
