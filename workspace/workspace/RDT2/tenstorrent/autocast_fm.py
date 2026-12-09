"""FP32-parameter FM with the successful CPU recipe's BF16 autocast boundaries.

This uses the existing resident NPU arithmetic kernels. A host instruction
graph records cast boundaries and constructs their adjoints, never tensor
values. Linear parameter gradients remain FP32 until the microbatch reduction;
the caller must round those sums to BF16 before accumulating the next microbatch.
Attention uses the mathematical SDPA formula, not CPU Flash's rounding scheme.
"""
import ttnn
import ttml
from ttml.common.utils import no_grad

from tenstorrent.resident_program import ProgramSequence, dispatch_program
from tenstorrent.resident_expert import copy_rectangle
from tenstorrent.ttml_fm import TTMLFMExpert


class AutocastInstructions:
    def __init__(self, device, programs):
        self.device = device
        self.programs = programs
        self.sequence = ProgramSequence()
        self.nodes = []
        self.gradients = {}
        self.ones = {}

    def empty(self, shape, dtype):
        return ttnn.empty(shape, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.device)

    def node(self, value, op='input', inputs=(), extra=None):
        index = len(self.nodes)
        self.nodes.append((value, op, inputs, extra))
        return index

    def phase(self, op, a, b, output, m, n, k=0, ta=0, tb=0, heads=1, ga=1, gb=1):
        self.sequence.append([a,b,output], [[op,0,1,2,m,n,k,ta,tb,heads,ga,gb,
            int(output.dtype == ttnn.bfloat16)]])

    def cast_value(self, value, dtype):
        if value.dtype == dtype: return value
        output = self.empty(tuple(value.shape), dtype)
        shape = tuple(value.shape); heads = shape[0]*shape[1]
        assert heads==1 or shape[-2]%32==0
        self.phase(13,value,value,output,heads*32*((shape[-2]+31)//32),32*((shape[-1]+31)//32),
                   k=shape[-1],ta=heads*shape[-2])
        return output

    def cast(self, index, dtype):
        value = self.nodes[index][0]
        return index if value.dtype == dtype else self.node(self.cast_value(value,dtype),'cast',(index,))

    def clean(self, value, rows=None):
        shape = tuple(value.shape)
        if rows is None: rows = shape[-2]
        assert shape[:2] == (1,1)
        return copy_rectangle(value, rows, shape[-1], self.sequence)

    def linear(self, index, weight, bias=None, head_shape=None):
        x = self.nodes[index][0]; w = self.nodes[weight][0]
        a = self.cast_value(x,ttnn.bfloat16); matrix = self.cast_value(w,ttnn.bfloat16)
        m,k = tuple(x.shape)[-2:]; n = w.shape[-2]
        if k%32: a = self.clean(a)
        if n%32 or k%32: matrix = self.clean(matrix)
        shape = head_shape if head_shape else (1,1,m,n)
        output = self.empty(shape,ttnn.bfloat16)
        raw = self.empty((1,1,m,n),ttnn.float32) if bias is not None else output
        self.phase(0,a,matrix,raw,m,32*((n+31)//32),32*((k+31)//32))
        vector = None
        if bias is not None:
            vector = self.cast_value(self.nodes[bias][0],ttnn.bfloat16)
            if n%32: vector = self.clean(vector)
            self.phase(10,raw,vector,output,32*((m+31)//32),32*((n+31)//32))
        if m%32 or n%32:
            assert head_shape is None
            output = self.clean(output)
        return self.node(output,'linear',(index,weight) if bias is None else (index,weight,bias),
                         (a,matrix,m,k,n))

    def binary(self, left, right, multiply=False):
        a,b = self.nodes[left][0],self.nodes[right][0]
        dtype = ttnn.float32 if ttnn.float32 in (a.dtype,b.dtype) else ttnn.bfloat16
        broadcast = a.shape[-2]!=b.shape[-2] and b.shape[-2]==1 or a.shape[1]!=b.shape[1]
        assert not broadcast or tuple(b.shape)==(1,1,1,a.shape[-1])
        output = self.empty(tuple(a.shape),dtype)
        self.phase((9 if broadcast else 14) if multiply else (10 if broadcast else 6),a,b,output,
                   32*((a.shape[-2]+31)//32),32*((a.shape[-1]+31)//32),heads=a.shape[0]*a.shape[1])
        return self.node(output,'multiply' if multiply else 'add',(left,right),broadcast)

    def add_one(self, index):
        a = self.nodes[index][0]; output = self.empty(tuple(a.shape),a.dtype)
        self.phase(11,a,a,output,32*((a.shape[-2]+31)//32),32*((a.shape[-1]+31)//32))
        return self.node(output,'add_one',(index,))

    def silu(self, index):
        a = self.nodes[index][0]; shape=tuple(a.shape)
        if shape not in self.ones:
            self.ones[shape] = ttnn.ones(shape,dtype=a.dtype,layout=ttnn.TILE_LAYOUT,device=self.device)
        one = self.ones[shape]
        output = self.empty(shape,a.dtype)
        self.phase(4,a,one,output,32*((shape[-2]+31)//32),32*((shape[-1]+31)//32))
        return self.node(output,'silu',(index,),one)

    def norm(self, index, gain):
        a=self.nodes[index][0]; output=self.empty(tuple(a.shape),a.dtype)
        self.phase(7,a,a,output,32*((a.shape[-2]+31)//32),a.shape[-1],heads=a.shape[0]*a.shape[1])
        normalized=self.node(output,'norm',(index,))
        return self.binary(normalized,gain,True)

    def rectangle(self,index,rows,width,source_row=0,source_tile=0,head_shape=None):
        a=self.nodes[index][0]
        output=self.empty(head_shape if head_shape else (1,1,rows,width),a.dtype)
        copy_rectangle(a,rows,width,self.sequence,source_row=source_row,destination=output,source_tile=source_tile)
        return self.node(output,'rectangle',(index,),(rows,width,source_row,source_tile))

    def concatenate(self,left,right,rows=False):
        a,b=self.nodes[left][0],self.nodes[right][0]
        dtype=ttnn.float32 if ttnn.float32 in (a.dtype,b.dtype) else ttnn.bfloat16
        a,b=self.cast_value(a,dtype),self.cast_value(b,dtype)
        if rows:
            output=self.empty((1,1,32,1024),dtype)
            copy_rectangle(a,24,1024,self.sequence,destination=output)
            copy_rectangle(b,4,1024,self.sequence,destination=output,destination_row=24)
        else:
            output=self.empty((1,1,1,2048),dtype)
            copy_rectangle(a,1,1024,self.sequence,destination=output)
            copy_rectangle(b,1,1024,self.sequence,destination=output,destination_tile=32)
        return self.node(output,'concatenate',(left,right),rows)

    def attention(self,query,key,value,mask):
        q,k,v=[self.nodes[i][0] for i in (query,key,value)]
        assert q.dtype==k.dtype==v.dtype==ttnn.bfloat16
        length=k.shape[-2]; groups=k.shape[1]
        scores=self.empty((1,8,32,length),ttnn.float32)
        probability=self.empty((1,8,32,length),ttnn.float32)
        output=self.empty((1,1,32,1024),ttnn.bfloat16)
        self.phase(0,q,k,scores,32,length,128,heads=8,ga=8,gb=groups)
        self.phase(1,scores,mask,probability,32,length,heads=8,ga=8)
        self.phase(0,probability,v,output,32,128,length,tb=1,heads=8,ga=8,gb=groups)
        return self.node(output,'attention',(query,key,value),(probability,groups,length))

    def sum_rows(self,value,shape,dtype):
        output=self.empty(shape,dtype)
        self.phase(12,value,value,output,32*((value.shape[-2]+31)//32),32*((value.shape[-1]+31)//32),
                   heads=value.shape[0]*value.shape[1])
        return output

    def product(self,a,b,dtype,broadcast=False):
        output=self.empty(tuple(a.shape),dtype)
        self.phase(9 if broadcast else 14,a,b,output,32*((a.shape[-2]+31)//32),
                   32*((a.shape[-1]+31)//32),heads=a.shape[0]*a.shape[1])
        return output

    def accumulate(self,index,value,unrounded=False):
        original=self.nodes[index][0]
        if not unrounded: value=self.cast_value(value,original.dtype)
        if tuple(value.shape)!=tuple(original.shape):
            assert tuple(original.shape)[:2]==(1,1)
            value=copy_rectangle(value,original.shape[-2],original.shape[-1],self.sequence)
        if index in self.gradients:
            output=self.empty(tuple(original.shape),value.dtype)
            self.phase(6,self.gradients[index],value,output,32*((original.shape[-2]+31)//32),
                       32*((original.shape[-1]+31)//32),heads=original.shape[0]*original.shape[1])
            value=output
        self.gradients[index]=value

    def backward(self, output, seed):
        self.sequence=ProgramSequence(); self.gradients={output:seed}
        for index in reversed(range(len(self.nodes))):
            if index not in self.gradients: continue
            a,op,inputs,extra=self.nodes[index]; dy=self.gradients[index]
            if op=='input': continue
            values=[self.nodes[i][0] for i in inputs]
            if op in ('cast','add_one'):
                self.accumulate(inputs[0],dy)
            elif op in ('add','multiply'):
                dx=dy if op=='add' else self.product(dy,values[1],a.dtype,extra)
                db=dy if op=='add' else self.product(dy,values[0],a.dtype)
                self.accumulate(inputs[0],dx)
                if extra: db=self.sum_rows(db,tuple(values[1].shape),values[1].dtype)
                self.accumulate(inputs[1],db)
            elif op=='linear':
                x,w,m,k,n=extra
                if m%32 or n%32: dy=self.clean(dy)
                dx=self.empty(tuple(x.shape),ttnn.bfloat16)
                dw=self.empty(tuple(w.shape),ttnn.float32)
                self.phase(0,dy,w,dx,m,32*((k+31)//32),32*((n+31)//32),tb=1)
                self.phase(0,dy,x,dw,n,32*((k+31)//32),32*((m+31)//32),ta=1,tb=1)
                if m%32 or k%32: dx=self.clean(dx)
                if n%32 or k%32: dw=self.clean(dw)
                self.accumulate(inputs[0],dx)
                self.accumulate(inputs[1],dw,True)
                if len(inputs)==3:
                    db=self.sum_rows(dy,tuple(values[2].shape),ttnn.float32)
                    if n%32: db=self.clean(db)
                    self.accumulate(inputs[2],db,True)
            elif op=='silu':
                dx=self.empty(tuple(a.shape),a.dtype);unused=self.empty(tuple(a.shape),a.dtype)
                self.sequence.append([values[0],extra,dy,dx,unused],[[5,0,1,3,
                    32*((a.shape[-2]+31)//32),32*((a.shape[-1]+31)//32),0,0,0,1,1,1,
                    int(a.dtype==ttnn.bfloat16),2,4]])
                self.accumulate(inputs[0],dx)
            elif op=='norm':
                dx=self.empty(tuple(a.shape),a.dtype)
                self.phase(8,values[0],dy,dx,32*((a.shape[-2]+31)//32),a.shape[-1],heads=a.shape[0]*a.shape[1])
                self.accumulate(inputs[0],dx)
            elif op=='rectangle':
                rows,width,source_row,source_tile=extra
                dx=ttnn.zeros(tuple(values[0].shape),dtype=values[0].dtype,layout=ttnn.TILE_LAYOUT,device=self.device)
                copy_rectangle(dy,rows,width,self.sequence,destination=dx,destination_row=source_row,destination_tile=source_tile)
                self.accumulate(inputs[0],dx)
            elif op=='concatenate':
                if extra:
                    dx=copy_rectangle(dy,24,1024,self.sequence)
                    db=copy_rectangle(dy,4,1024,self.sequence,source_row=24)
                else:
                    dx=copy_rectangle(dy,1,1024,self.sequence)
                    db=copy_rectangle(dy,1,1024,self.sequence,source_tile=32)
                self.accumulate(inputs[0],dx);self.accumulate(inputs[1],db)
            elif op=='attention':
                probability,groups,length=extra
                dp=self.empty((1,8,32,length),ttnn.float32)
                ds=self.empty((1,8,32,length),ttnn.float32)
                dq=self.empty(tuple(values[0].shape),ttnn.bfloat16)
                self.phase(0,dy,values[2],dp,32,length,128,heads=8,ga=8,gb=groups)
                self.phase(2,probability,dp,ds,32,length,heads=8,ga=8,gb=8)
                self.phase(0,ds,values[1],dq,32,128,length,tb=1,heads=8,ga=8,gb=groups)
                self.accumulate(inputs[0],dq)
                # The frozen cross cache has no derivative. Self attention
                # has four KV heads and must sum both query-head contributions
                # in FP32 before rounding the shared gradient once.
                if self.nodes[inputs[1]][1]!='input':
                    dk8=self.empty((1,8,length,128),ttnn.bfloat16)
                    dv8=self.empty((1,8,length,128),ttnn.bfloat16)
                    dk=self.empty(tuple(values[1].shape),ttnn.bfloat16)
                    dv=self.empty(tuple(values[2].shape),ttnn.bfloat16)
                    self.phase(0,ds,values[0],dk8,length,128,32,ta=1,tb=1,heads=8,ga=8,gb=8)
                    self.phase(0,probability,dy,dv8,length,128,32,ta=1,tb=1,heads=8,ga=8,gb=8)
                    self.phase(3,dk8,dk8,dk,length,128,heads=groups,ga=8,gb=8)
                    self.phase(3,dv8,dv8,dv,length,128,heads=groups,ga=8,gb=8)
                    self.accumulate(inputs[1],dk);self.accumulate(inputs[2],dv)
            else: raise AssertionError(op)
        dispatch_program(self.sequence.tensors,self.sequence.phases,self.programs)


class AutocastResidentExpert(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,state,action,embedding,self_mask,cross_mask,programs,plans,trace,names,*inputs):
        sources=[value.get_value(ttml.autograd.PreferredPrecision.NATIVE)
                 for value in [state,action,embedding,self_mask,cross_mask,*inputs]]
        signature=tuple((tuple(value.shape),value.dtype) for value in sources)
        if signature in plans:
            plan=plans[signature]
            for position,value in zip(plan['forward_bindings'],sources):
                if position is not None: plan['forward'].tensors[position]=value
            dispatch_program(plan['forward'].tensors,plan['forward'].phases,programs)
            ctx.plan=plan;ctx.sources=sources;ctx.names=names
            trace.update(plan['trace'])
            return plan['graph'].nodes[plan['output']][0]
        graph=AutocastInstructions(state.get_value(ttml.autograd.PreferredPrecision.NATIVE).device(),programs)
        p={name:graph.node(value.get_value(ttml.autograd.PreferredPrecision.NATIVE)) for name,value in zip(names,inputs[28:])}
        s=graph.node(state.get_value(ttml.autograd.PreferredPrecision.NATIVE))
        x=graph.node(action.get_value(ttml.autograd.PreferredPrecision.NATIVE))
        t=graph.node(embedding.get_value(ttml.autograd.PreferredPrecision.NATIVE))
        t=graph.linear(t,p['model.t_embedder.mlp.0.weight'],p['model.t_embedder.mlp.0.bias'])
        t=graph.linear(graph.silu(t),p['model.t_embedder.mlp.2.weight'],p['model.t_embedder.mlp.2.bias'])
        for layer in [0,2,4]:
            s=graph.linear(s,p[f'state_adaptor.{layer}.weight'],p[f'state_adaptor.{layer}.bias'])
            x=graph.linear(x,p[f'act_adaptor.{layer}.weight'],p[f'act_adaptor.{layer}.bias'])
            if layer!=4: s,x=graph.silu(s),graph.silu(x)
        s=graph.binary(s,p['model.state_pos_emb'])
        condition=graph.concatenate(t,s)
        x=graph.concatenate(x,p['model.register_tokens'],True)
        x=graph.binary(x,p['model.x_pos_emb'])
        mask=self_mask.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        cross=cross_mask.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        for layer in range(14):
            prefix=f'model.blocks.{layer}.'
            mod=graph.linear(graph.silu(condition),p[prefix+'adaLN_modulation.1.weight'],p[prefix+'adaLN_modulation.1.bias'])
            parts=[graph.rectangle(mod,1,1024,source_tile=32*i) for i in range(9)]
            for part,kind in enumerate(['self','cross','ffn']):
                norm={'self':'attn_norm','cross':'cross_norm','ffn':'ffn_norm'}[kind]
                h=graph.norm(x,p[prefix+norm+'.weight'])
                h=graph.binary(h,graph.add_one(parts[3*part+1]),True)
                h=graph.binary(h,parts[3*part])
                if kind=='ffn':
                    h1=graph.linear(h,p[prefix+'ffn.w1.weight'])
                    h3=graph.linear(h,p[prefix+'ffn.w3.weight'])
                    branch=graph.linear(graph.binary(graph.silu(h1),h3,True),p[prefix+'ffn.w2.weight'])
                else:
                    attn=prefix+('attn.' if kind=='self' else 'cross_attn.')
                    q=graph.linear(h,p[attn+'wq.weight'],head_shape=(1,8,32,128))
                    q=graph.cast(graph.norm(q,p[attn+'norm_q.weight']),ttnn.bfloat16)
                    if kind=='self':
                        kv=graph.linear(h,p[attn+'wkv.weight'])
                        key=graph.rectangle(kv,32,512,head_shape=(1,4,32,128))
                        value=graph.rectangle(kv,32,512,source_tile=16,head_shape=(1,4,32,128))
                        key=graph.cast(graph.norm(key,p[attn+'norm_k.weight']),ttnn.bfloat16)
                    else:
                        key,value=[graph.node(v.get_value(ttml.autograd.PreferredPrecision.NATIVE)) for v in inputs[2*layer:2*layer+2]]
                    branch=graph.linear(graph.attention(q,key,value,mask if kind=='self' else cross),p[attn+'wo.weight'])
                x=graph.binary(x,graph.binary(branch,parts[3*part+2],True))
            trace[f'block_{layer}']=ttml.autograd.create_tensor(graph.nodes[x][0],False)
        mod=graph.linear(graph.silu(condition),p['model.final_layer.adaLN_modulation.1.weight'],p['model.final_layer.adaLN_modulation.1.bias'])
        shift=graph.rectangle(mod,1,1024);scale=graph.rectangle(mod,1,1024,source_tile=32)
        x=graph.binary(graph.norm(x,p['model.final_layer.ffn_norm.weight']),graph.add_one(scale),True)
        x=graph.binary(x,shift)
        x=graph.linear(x,p['model.final_layer.ffn.fc1.weight'],p['model.final_layer.ffn.fc1.bias'])
        x=graph.linear(graph.silu(x),p['model.final_layer.ffn.fc2.weight'],p['model.final_layer.ffn.fc2.bias'])
        x=graph.rectangle(x,24,20)
        dispatch_program(graph.sequence.tensors,graph.sequence.phases,programs)
        plan={'graph':graph,'output':x,'parameters':p,'forward':graph.sequence,
            'forward_bindings':[graph.sequence.indices.get((value.buffer_address(),value.dtype)) for value in sources],
            'initial_sources':sources,'trace':dict(trace)}
        plans[signature]=plan
        ctx.plan=plan;ctx.sources=sources;ctx.names=names
        return graph.nodes[x][0]

    @staticmethod
    def backward(ctx,dy):
        plan=ctx.plan;graph=plan['graph']
        if 'backward' not in plan:
            graph.backward(plan['output'],dy)
            plan['backward']=graph.sequence
            plan['backward_bindings']=[graph.sequence.indices.get((value.buffer_address(),value.dtype))
                for value in [*plan['initial_sources'],dy]]
        else:
            for position,value in zip(plan['backward_bindings'],[*ctx.sources,dy]):
                if position is not None:plan['backward'].tensors[position]=value
            dispatch_program(plan['backward'].tensors,plan['backward'].phases,graph.programs)
        return None,None,None,None,None,*([None]*28),*(graph.gradients.get(plan['parameters'][name]) for name in ctx.names)


class AutocastFMExpert(TTMLFMExpert):
    def __init__(self,config,checkpoint):
        super().__init__(config,checkpoint,dtype=ttnn.float32)
        self.linear_gradient_names={name for name,value in checkpoint.items()
            if value.ndim==2 or (name.endswith('.bias'))}
        self.linear_gradient_names.discard('model.x_pos_emb')
        self.autocast_plans={}

    def predict_velocity(self,state,noisy_action,timestep,cache,cross_mask):
        phase=ttnn.multiply(ttnn.typecast(timestep,ttnn.float32),self.frequencies)
        embedding=ttml.autograd.create_tensor(ttnn.concat([ttnn.cos(phase),ttnn.sin(phase)],dim=3),False)
        names=[name for name,_ in self.parameters.items()]
        cache=[tuple(ttml.autograd.create_tensor(ttnn.typecast(value.get_value(ttml.autograd.PreferredPrecision.NATIVE),ttnn.bfloat16),False)
                     for value in pair) for pair in cache]
        self.trace={}
        result=AutocastResidentExpert.apply(state,noisy_action,embedding,self.self_mask,cross_mask,
            self.expert_programs,self.autocast_plans,self.trace,names,*[value for pair in cache for value in pair],
            *[self.parameters[name] for name in names])
        self.trace['prediction']=result
        return result

    def predict_action(self,state,noise,cache,cross_mask):
        device=state.get_value(ttml.autograd.PreferredPrecision.NATIVE).device()
        time=ttnn.zeros((1,1,1,1),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device)
        value=noise.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        steps=self.config['noise_scheduler']['num_inference_timesteps']
        with no_grad():
            for _ in range(steps):
                prediction=self.predict_velocity(state,ttml.autograd.create_tensor(value,False),time,cache,cross_mask)
                update=ttnn.multiply(ttnn.typecast(prediction.get_value(ttml.autograd.PreferredPrecision.NATIVE),ttnn.float32),1/steps)
                update=ttnn.typecast(ttnn.typecast(update,ttnn.bfloat16),ttnn.float32)
                value=ttnn.add(value,update)
                time=ttnn.add(time,1/steps,fast_and_approximate_mode=False)
        return ttml.autograd.create_tensor(value,False)
