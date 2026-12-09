"""FP32 language arithmetic with BF16-stored checkpoint parameters.

Token-derived grouping/lookup tables are host metadata. All learned lookup,
gain and repeated-token gradient accumulation run on NPU, without a dense
vocabulary-by-sequence multiplication or BF16 gradient accumulation.
"""
import torch
import ttnn
import ttml
from tenstorrent.resident_program import ProgramSequence,dispatch_program
from tenstorrent.resident_expert import linear_forward,copy_rectangle


def embedding_metadata(ids,width,device):
    assert ids.ndim==2 and ids.shape[0]==1 and ids.shape[-1]%32==0
    unique,inverse=torch.unique(ids[0],sorted=True,return_inverse=True)
    grouped=torch.nn.functional.one_hot(inverse,num_classes=len(unique)).T.contiguous().float()
    grouped=ttnn.from_torch(grouped.reshape(1,1,*grouped.shape),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
    lookup=ids.to(torch.uint32).reshape(1,1,-1,1).expand(1,1,-1,width).contiguous()
    lookup=ttnn.from_torch(lookup,dtype=ttnn.uint32,layout=ttnn.TILE_LAYOUT,device=device)
    return lookup,grouped,unique.tolist()


class FP32Embedding(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,tokens,weight,metadata,programs):
        lookup,grouped,unique=metadata
        value=weight.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        assert value.dtype in (ttnn.bfloat16,ttnn.float32) and tuple(value.shape)[:2]==(1,1)
        assert all(0<=i<value.shape[-2] for i in unique)
        ctx.save_for_backward(grouped);ctx.unique=unique;ctx.shape=tuple(value.shape);ctx.programs=programs
        return ttnn.typecast(ttnn.gather(value,dim=2,index=lookup),ttnn.float32)

    @staticmethod
    def backward(ctx,dy):
        assert dy.dtype==ttnn.float32
        grouped,=ctx.saved_tensors;sequence=ProgramSequence()
        unique_gradients,_=linear_forward(grouped,ttnn.transpose(dy,-1,-2),None,sequence)
        gradient=ttnn.zeros(ctx.shape,dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=dy.device())
        width=ctx.shape[-1];assert width%32==0
        for index,token in enumerate(ctx.unique):
            copy_rectangle(unique_gradients,1,width,sequence,source_row=index%32,destination=gradient,
                destination_row=token%32,source_tile=(index//32)*(width//32),destination_tile=(token//32)*(width//32))
        dispatch_program(sequence.tensors,sequence.phases,ctx.programs)
        return None,gradient


class FP32Gain(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,x,gain,programs):
        value=x.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        weight=ttnn.typecast(gain.get_value(ttml.autograd.PreferredPrecision.NATIVE),ttnn.float32)
        assert value.dtype==ttnn.float32 and tuple(value.shape)[:2]==(1,1)
        assert tuple(weight.shape)==(1,1,1,value.shape[-1])
        ctx.save_for_backward(value,weight);ctx.programs=programs
        return ttnn.multiply(value,weight,fast_and_approximate_mode=False)

    @staticmethod
    def backward(ctx,dy):
        value,weight=ctx.saved_tensors;assert dy.dtype==ttnn.float32
        dx=ttnn.multiply(dy,weight,fast_and_approximate_mode=False)
        product=ttnn.multiply(dy,value,fast_and_approximate_mode=False)
        ones=ttnn.ones((1,1,1,value.shape[-2]),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=dy.device())
        sequence=ProgramSequence()
        gradient,_=linear_forward(ones,ttnn.transpose(product,-1,-2),None,sequence)
        dispatch_program(sequence.tensors,sequence.phases,ctx.programs)
        return dx,gradient
