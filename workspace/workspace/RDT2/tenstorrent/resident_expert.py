"""All trainable FM expert computation in one native program per direction.

The nontrainable sinusoidal timestep features are prepared on NPU before
entry. Robot inputs, adaptors, fourteen blocks and output head stay resident.
"""
import ttnn
import ttml
from ttml.autograd.function import FunctionContext

from tenstorrent.resident_block import ResidentBlockStack,input_modulation,input_modulation_backward
from tenstorrent.resident_program import ProgramSequence,dispatch_program


def copy_rectangle(value,rows,width,sequence,source_row=0,destination=None,destination_row=0,source_tile=0,destination_tile=0):
    assert value.dtype in (ttnn.bfloat16,ttnn.float32) and rows>0 and width>0
    assert not source_row or source_row+rows<=32
    assert not destination_row or destination_row+rows<=32
    if destination is None:
        destination=ttnn.empty((1,1,rows,width),dtype=value.dtype,layout=ttnn.TILE_LAYOUT,device=value.device())
    m,n=32*((rows+31)//32),32*((width+31)//32)
    sequence.append([value,destination],[[13,0,0,1,m,n,width if width!=n else 0,
        rows if rows!=1 or source_row else 0,destination_row,1,source_row+1,1,2,source_tile,0,destination_tile]])
    return destination


def linear_forward(x,weight,bias,sequence):
    m,k=tuple(x.shape)[-2:];n,wk=tuple(weight.shape)[-2:]
    assert k==wk and x.dtype==weight.dtype and x.dtype in (ttnn.bfloat16,ttnn.float32)
    mp,kp,np=32*((m+31)//32),32*((k+31)//32),32*((n+31)//32)
    clean=copy_rectangle(x,m,k,sequence) if m!=mp or k!=kp else x
    matrix=copy_rectangle(weight,n,k,sequence) if n!=np or k!=kp else weight
    output=ttnn.empty((1,1,m,n),dtype=x.dtype,layout=ttnn.TILE_LAYOUT,device=x.device())
    if bias is None:
        sequence.append([clean,matrix,output],[[0,0,1,2,m,np,kp,0,0,1,1,1,2]])
    else:
        vector=copy_rectangle(bias,1,n,sequence) if n!=np else bias
        raw=ttnn.empty((1,1,m,n),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=x.device())
        sequence.append([clean,matrix,vector,raw,output],
            [[0,0,1,3,m,np,kp,0,0,1,1,1,0],[10,3,2,4,mp,np,0,0,0,1,1,1,2]])
    if m!=mp or n!=np:output=copy_rectangle(output,m,n,sequence)
    return output,(clean,matrix,bias)


def linear_backward(saved,dy,sequence):
    x,weight,bias=saved
    m,k=tuple(x.shape)[-2:];n=weight.shape[-2]
    mp,kp,np=32*((m+31)//32),32*((k+31)//32),32*((n+31)//32)
    seed=copy_rectangle(dy,m,n,sequence) if m!=mp or n!=np else dy
    dx,dw=ttnn.empty_like(x),ttnn.empty_like(weight)
    sequence.append([seed,weight,x,dx,dw],
        [[0,0,1,3,m,kp,np,0,1,1,1,1,2],[0,0,2,4,n,kp,mp,1,1,1,1,1,2]])
    if m!=mp or k!=kp:dx=copy_rectangle(dx,m,k,sequence)
    if n!=np or k!=kp:dw=copy_rectangle(dw,n,k,sequence)
    db=None
    if bias is not None:
        if m==1:db=seed
        else:
            db=ttnn.empty_like(bias)
            sequence.append([seed,db],[[12,0,0,1,mp,np,0,0,0,1,1,1,2]])
            if n!=np:db=copy_rectangle(db,1,n,sequence)
    return dx,dw,db


def silu_forward(x,ones,sequence):
    m,n=tuple(x.shape)[-2:];mp=32*((m+31)//32);np=32*((n+31)//32)
    clean=copy_rectangle(x,m,n,sequence) if m!=mp or n!=np else x
    output=ttnn.empty_like(x)
    sequence.append([clean,ones,output],[[4,0,1,2,mp,np,0,0,0,1,1,1,1]])
    return output,clean


def silu_backward(saved,dy,ones,sequence):
    m,n=tuple(saved.shape)[-2:];mp=32*((m+31)//32);np=32*((n+31)//32)
    seed=copy_rectangle(dy,m,n,sequence) if m!=mp or n!=np else dy
    output,unused=ttnn.empty_like(saved),ttnn.empty_like(saved)
    sequence.append([saved,ones,seed,output,unused],[[5,0,1,3,mp,np,0,0,0,1,1,1,2,2,4]])
    return output


def adaptor_forward(x,parameters,ones,sequence):
    a,l0=linear_forward(x,*parameters[:2],sequence)
    a,s0=silu_forward(a,ones,sequence)
    a,l1=linear_forward(a,*parameters[2:4],sequence)
    a,s1=silu_forward(a,ones,sequence)
    a,l2=linear_forward(a,*parameters[4:6],sequence)
    return a,(l0,s0,l1,s1,l2)


def adaptor_backward(saved,dy,ones,sequence):
    l0,s0,l1,s1,l2=saved
    dy,w2,b2=linear_backward(l2,dy,sequence)
    dy=silu_backward(s1,dy,ones,sequence)
    dy,w1,b1=linear_backward(l1,dy,sequence)
    dy=silu_backward(s0,dy,ones,sequence)
    dy,w0,b0=linear_backward(l0,dy,sequence)
    return dy,(w0,b0,w1,b1,w2,b2)


class ResidentExpert(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,state,action,embedding,self_mask,cross_mask,ones,block_ones,programs,trace,names,*inputs):
        assert len(inputs)==28+len(names)
        p=dict(zip(names,inputs[28:]))
        native={name:value.get_value(ttml.autograd.PreferredPrecision.NATIVE) for name,value in p.items()}
        sequence=ProgramSequence()
        t,l0=linear_forward(embedding.get_value(ttml.autograd.PreferredPrecision.NATIVE),
            native['model.t_embedder.mlp.0.weight'],native['model.t_embedder.mlp.0.bias'],sequence)
        t,s0=silu_forward(t,ones,sequence)
        t,l1=linear_forward(t,native['model.t_embedder.mlp.2.weight'],native['model.t_embedder.mlp.2.bias'],sequence)
        state_params=[native[f'state_adaptor.{i}.{kind}'] for i in [0,2,4] for kind in ['weight','bias']]
        state_value,state_saved=adaptor_forward(state.get_value(ttml.autograd.PreferredPrecision.NATIVE),state_params,ones,sequence)
        state_condition=ttnn.empty_like(state_value)
        sequence.append([state_value,native['model.state_pos_emb'],state_condition],[[6,0,1,2,32,1024,0,0,0,1,1,1,1]])
        condition=ttnn.empty((1,1,1,2048),dtype=t.dtype,layout=ttnn.TILE_LAYOUT,device=t.device())
        copy_rectangle(t,1,1024,sequence,destination=condition)
        copy_rectangle(state_condition,1,1024,sequence,destination=condition,destination_tile=32)
        action_params=[native[f'act_adaptor.{i}.{kind}'] for i in [0,2,4] for kind in ['weight','bias']]
        value,action_saved=adaptor_forward(action.get_value(ttml.autograd.PreferredPrecision.NATIVE),action_params,ones,sequence)
        tokens=ttnn.empty((1,1,32,1024),dtype=t.dtype,layout=ttnn.TILE_LAYOUT,device=t.device())
        copy_rectangle(value,24,1024,sequence,destination=tokens)
        copy_rectangle(native['model.register_tokens'],4,1024,sequence,destination=tokens,destination_row=24)
        position=copy_rectangle(native['model.x_pos_emb'],28,1024,sequence)
        value=ttnn.empty_like(tokens)
        sequence.append([tokens,position,value],[[6,0,1,2,32,1024,0,0,0,1,1,1,1]])
        trace['input_tokens']=ttml.autograd.create_tensor(value,False)
        trace['timestep_condition']=ttml.autograd.create_tensor(condition,False)
        block_inputs=[];block_names=[]
        for i in range(14):
            bn=[f'model.blocks.{i}.'+suffix for suffix in [
                'adaLN_modulation.1.weight','adaLN_modulation.1.bias','attn_norm.weight',
                'attn.wq.weight','attn.wkv.weight','attn.norm_q.weight','attn.norm_k.weight','attn.wo.weight',
                'cross_norm.weight','cross_attn.wq.weight','cross_attn.norm_q.weight','cross_attn.wo.weight',
                'ffn_norm.weight','ffn.w1.weight','ffn.w3.weight','ffn.w2.weight']]
            block_names.append(bn)
            block_inputs.extend([ttml.autograd.create_tensor(condition,True),*inputs[2*i:2*i+2],*[p[name] for name in bn]])
        stack=FunctionContext()
        value=ResidentBlockStack.forward(stack,ttml.autograd.create_tensor(value,True),self_mask,cross_mask,block_ones,sequence,trace,*block_inputs)
        mod_silu,mod_silu_saved=silu_forward(condition,ones,sequence)
        mod,mod_linear=linear_forward(mod_silu,native['model.final_layer.adaLN_modulation.1.weight'],
            native['model.final_layer.adaLN_modulation.1.bias'],sequence)
        shift=copy_rectangle(mod,1,1024,sequence)
        scale=copy_rectangle(mod,1,1024,sequence,source_tile=32)
        mod_input=input_modulation(value,native['model.final_layer.ffn_norm.weight'],shift,scale,sequence)
        hidden,fc1=linear_forward(mod_input[-1],native['model.final_layer.ffn.fc1.weight'],native['model.final_layer.ffn.fc1.bias'],sequence)
        hidden,head_silu=silu_forward(hidden,ones,sequence)
        raw,fc2=linear_forward(hidden,native['model.final_layer.ffn.fc2.weight'],native['model.final_layer.ffn.fc2.bias'],sequence)
        output=copy_rectangle(raw,24,20,sequence)
        assert len(sequence.phases)==843
        dispatch_program(sequence.tensors,sequence.phases,programs)
        ctx.prefix=(l0,s0,l1,state_saved,action_saved)
        ctx.head=(mod_silu_saved,mod_linear,mod_input,fc1,head_silu,fc2)
        ctx.stack=stack;ctx.block_names=block_names;ctx.names=names
        ctx.ones=ones;ctx.programs=programs
        ctx.forward_phases=len(sequence.phases)
        return output

    @staticmethod
    def backward(ctx,dy):
        sequence=ProgramSequence();gradients={}
        mod_silu_saved,mod_linear,mod_input,fc1,head_silu,fc2=ctx.head
        seed=copy_rectangle(dy,24,20,sequence)
        padded=ttnn.empty((1,1,32,20),dtype=dy.dtype,layout=ttnn.TILE_LAYOUT,device=dy.device())
        copy_rectangle(seed,24,20,sequence,destination=padded)
        dy,w,b=linear_backward(fc2,padded,sequence)
        gradients['model.final_layer.ffn.fc2.weight']=w;gradients['model.final_layer.ffn.fc2.bias']=b
        dy=silu_backward(head_silu,dy,ctx.ones,sequence)
        dy,w,b=linear_backward(fc1,dy,sequence)
        gradients['model.final_layer.ffn.fc1.weight']=w;gradients['model.final_layer.ffn.fc1.bias']=b
        dx,norm,shift,scale=input_modulation_backward(mod_input,dy,None,sequence)
        gradients['model.final_layer.ffn_norm.weight']=norm
        mod_grad=ttnn.empty_like(mod_linear[2])
        copy_rectangle(shift,1,1024,sequence,destination=mod_grad)
        copy_rectangle(scale,1,1024,sequence,destination=mod_grad,destination_tile=32)
        dc,w,b=linear_backward(mod_linear,mod_grad,sequence)
        gradients['model.final_layer.adaLN_modulation.1.weight']=w;gradients['model.final_layer.adaLN_modulation.1.bias']=b
        dc=silu_backward(mod_silu_saved,dc,ctx.ones,sequence)
        ctx.stack.programs=sequence
        result=ResidentBlockStack.backward(ctx.stack,dx)
        cache_gradients=[]
        for i in reversed(range(14)):
            group=result[3+19*i:3+19*(i+1)]
            total=ttnn.empty_like(dc)
            sequence.append([dc,group[0],total],[[6,0,1,2,32,2048,0,0,0,1,1,1,1]])
            dc=total
            gradients.update(zip(ctx.block_names[i],group[3:]))
        for i in range(14):cache_gradients.extend(result[3+19*i+1:3+19*i+3])
        time_grad=copy_rectangle(dc,1,1024,sequence)
        state_grad=copy_rectangle(dc,1,1024,sequence,source_tile=32)
        gradients['model.state_pos_emb']=state_grad
        l0,s0,l1,state_saved,action_saved=ctx.prefix
        state_dx,values=adaptor_backward(state_saved,state_grad,ctx.ones,sequence)
        gradients.update(zip([f'state_adaptor.{i}.{kind}' for i in [0,2,4] for kind in ['weight','bias']],values))
        time_grad,w,b=linear_backward(l1,time_grad,sequence)
        gradients['model.t_embedder.mlp.2.weight']=w;gradients['model.t_embedder.mlp.2.bias']=b
        time_grad=silu_backward(s0,time_grad,ctx.ones,sequence)
        embedding_grad,w,b=linear_backward(l0,time_grad,sequence)
        gradients['model.t_embedder.mlp.0.weight']=w;gradients['model.t_embedder.mlp.0.bias']=b
        gradients['model.x_pos_emb']=copy_rectangle(result[0],28,1024,sequence)
        gradients['model.register_tokens']=copy_rectangle(result[0],4,1024,sequence,source_row=24)
        action_grad=copy_rectangle(result[0],24,1024,sequence)
        action_dx,values=adaptor_backward(action_saved,action_grad,ctx.ones,sequence)
        gradients.update(zip([f'act_adaptor.{i}.{kind}' for i in [0,2,4] for kind in ['weight','bias']],values))
        assert len(gradients)==250
        assert len(sequence.phases)==1228+2*sum(sum(stage.stages[1].requires) for stage in ctx.stack.stages)
        dispatch_program(sequence.tensors,sequence.phases,ctx.programs)
        return state_dx,action_dx,embedding_grad,None,None,*cache_gradients,*(gradients.get(name) for name in ctx.names)


def sample_action(state,noise,embeddings,self_mask,cross_mask,ones,block_ones,step,programs,plans,trace,names,*inputs):
    """Reuse native scratch/schedules, rebinding every input and live parameter."""
    sources=[v.get_value(ttml.autograd.PreferredPrecision.NATIVE)
             for v in [state,noise,*embeddings,self_mask,cross_mask,*inputs]]+[ones,block_ones,step]
    seen={};signature=[]
    for v in sources:
        key=(v.buffer_address(),v.dtype)
        if key not in seen:seen[key]=len(seen)
        signature.append((tuple(v.shape),v.dtype,seen[key]))
    cached=plans.get('schedule')
    rebuild=cached is None or cached['signature']!=signature
    if not rebuild:
        assert cached['device']==sources[0].device()
        # Diagnostic trace tensors may alias the previous scratch. A new
        # plan keeps such caller-owned inputs intact throughout this request.
        rebuild=any((v.buffer_address(),v.dtype) in cached['scratch_buffers'] for v in sources)
    if rebuild:
        sequence=ProgramSequence()
        value=copy_rectangle(sources[1],24,20,sequence)
        for embedding in embeddings:
            context=FunctionContext()
            velocity=ResidentExpert.forward(context,state,ttml.autograd.create_tensor(value,False),embedding,
                self_mask,cross_mask,ones,block_ones,sequence,trace,names,*inputs)
            trace['prediction']=ttml.autograd.create_tensor(velocity,False)
            update,result=ttnn.empty_like(value),ttnn.empty_like(value)
            sequence.append([value,velocity,step,update,result],
                [[14,1,2,3,32,32,0,0,0,1,1,1,1],[6,0,3,4,32,32,0,0,0,1,1,1,1]])
            value=result
        assert len(sequence.phases)==1+845*len(embeddings)
        bindings=[sequence.indices.get((v.buffer_address(),v.dtype)) for v in sources]
        output=sequence.indices[(value.buffer_address(),value.dtype)]
        input_indices={i for i in bindings if i is not None}
        cached={'signature':signature,'device':sources[0].device(),'sequence':sequence,'bindings':bindings,
                'output':output,'trace':dict(trace),
                'scratch_buffers':{(v.buffer_address(),v.dtype) for i,v in enumerate(sequence.tensors)
                                   if i not in input_indices and i!=output}}
        plans['schedule']=cached
    sequence=cached['sequence']
    for index,value in zip(cached['bindings'],sources):
        if index is not None:sequence.tensors[index]=value
    output=ttnn.empty_like(sequence.tensors[cached['output']])
    sequence.tensors[cached['output']]=output
    trace.update(cached['trace'])
    dispatch_program(sequence.tensors,sequence.phases,programs)
    return ttml.autograd.create_tensor(output,False)
