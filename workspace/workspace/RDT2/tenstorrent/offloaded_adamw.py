"""Full-parameter native AdamW with gradients/states stored in host RAM.

Autograd boundary callbacks offload completed parameter adjoints. Norms,
clipping, master/momentum/variance updates and visible casts run on NPU.
Host tensors are storage and serialization; no host optimizer arithmetic.
"""
import math
import pickle

import numpy as np
import torch
import ttnn
import ttml

from tenstorrent.clip_grad import Fp32ClipGradNorm


class OffloadedAdamW:
    def __init__(self,parameters,lr=1e-4,max_norm=1.0,progress=None,decay_names=None):
        self.parameters=parameters
        if decay_names is None:decay_names=set(parameters)
        assert set(decay_names)<=set(parameters)
        self.weight_decay={name:float(np.float32(0.01 if name in decay_names else 0.0)) for name in parameters}
        self.initial_lr=self.lr=float(np.float32(lr))
        self.max_norm=max_norm
        self.steps=0
        self.optimizers={}
        self.gradients={}
        self.norms={}
        self.norm_parameters=ttml.NamedParameters()
        self.global_clip=None
        self.empty_grad=ttml.autograd.create_tensor().get_grad()
        self.capture_order=[]
        self.progress=progress

    def get_initial_lr(self):
        return self.initial_lr

    def get_lr(self):
        return self.lr

    def set_lr(self,lr):
        self.lr=float(np.float32(lr))
        for optimizer in self.optimizers.values():optimizer.set_lr(self.lr)

    def begin(self,microbatch_weights=None):
        assert all(not p.is_grad_initialized() for p in self.parameters.values())
        self.gradients.clear();self.capture_order.clear()
        self.weights=[1.0] if microbatch_weights is None else list(microbatch_weights)
        assert self.weights and all(math.isfinite(w) and w>0 for w in self.weights)
        self.micro=0;self.captured=set()

    def capture(self,prefix=None):
        assert self.micro<len(self.weights)
        names=[name for name in self.parameters if (prefix is None or name.startswith(prefix)) and name not in self.captured]
        if prefix is not None:assert names,prefix
        for name in names:
            p=self.parameters[name]
            assert p.is_grad_initialized(),name
            gradient=p.get_grad()
            if len(self.weights)>1:
                device=gradient.device()
                gradient=ttnn.typecast(gradient,ttnn.float32)
                if self.weights[self.micro]!=1:
                    gradient=ttnn.multiply(gradient,float(np.float32(self.weights[self.micro])),fast_and_approximate_mode=False)
                if self.micro:
                    previous=ttnn.to_device(self.gradients[name],device)
                    gradient=ttnn.add(previous,gradient)
                    del previous
                if self.micro==len(self.weights)-1:
                    gradient=ttnn.multiply(gradient,float(np.float32(1.0/sum(self.weights))),fast_and_approximate_mode=False)
            self.gradients[name]=gradient.cpu()
            if self.micro==len(self.weights)-1:
                p.set_grad(ttnn.typecast(gradient,ttnn.float32))
                if name not in self.norms:
                    group=ttml.NamedParameters();group[name]=p
                    self.norms[name]=Fp32ClipGradNorm(group,self.max_norm,parallel_tiles=True)
                norm=self.norms[name](scale=False)
                if name not in self.norm_parameters:self.norm_parameters[name]=ttml.autograd.create_tensor(norm,True)
                self.norm_parameters[name].set_grad(norm)
            p.set_grad(self.empty_grad)
            self.captured.add(name)
            self.capture_order.append(name)
        if self.progress is not None:self.progress('backward',len(self.captured),len(self.parameters))

    def finish_backward(self):
        self.capture()
        assert self.captured==set(self.parameters)
        assert all(not p.is_grad_initialized() for p in self.parameters.values())
        self.micro+=1;self.captured.clear()

    def step(self,observer=None):
        assert set(self.gradients)==set(self.parameters)
        assert self.micro==len(self.weights)
        device=ttml.autograd.AutoContext.get_instance().get_device()
        if self.global_clip is None:self.global_clip=Fp32ClipGradNorm(self.norm_parameters,self.max_norm)
        norm=self.global_clip(scale=False)
        scalar=float(ttnn.to_torch(norm).reshape(-1)[0]);assert math.isfinite(scalar)
        for index,name in enumerate(sorted(self.parameters)):
            p=self.parameters[name]
            raw=ttnn.to_device(self.gradients[name],device)
            p.set_grad(ttnn.multiply(ttnn.typecast(raw,ttnn.float32),self.global_clip.coefficient,fast_and_approximate_mode=False))
            del raw
            if name not in self.optimizers:
                group=ttml.NamedParameters();group[name]=p
                self.optimizers[name]=ttml.optimizers.AdamWFullPrecision(group,
                    ttml.optimizers.AdamWFullPrecisionConfig.make(lr=self.initial_lr,beta1=0.9,beta2=0.999,epsilon=1e-8,weight_decay=self.weight_decay[name]))
                # SDK base LR is lazy: pin it before applying warmup LR.
                self.optimizers[name].get_initial_lr()
            else:
                state=self.optimizers[name].get_state_dict()
                for field in ['master_weights','exp_avg','exp_avg_sq']:
                    tensor=state[field][name]
                    tensor.set_value(ttnn.to_device(tensor.get_value(ttml.autograd.PreferredPrecision.NATIVE),device))
                del state,tensor
            optimizer=self.optimizers[name]
            optimizer.set_lr(self.lr)
            if observer is not None:observer('before',name,p,optimizer)
            optimizer.step()
            state=optimizer.get_state_dict()
            assert state['steps']==self.steps+1
            for field in ['master_weights','exp_avg','exp_avg_sq']:
                tensor=state[field][name]
                tensor.set_value(tensor.get_value(ttml.autograd.PreferredPrecision.NATIVE).cpu())
            if observer is not None:observer('after',name,p,optimizer)
            p.set_grad(self.empty_grad)
            del state,tensor,optimizer
            if self.progress is not None:self.progress('optimizer',index+1,len(self.parameters))
        self.steps+=1
        return scalar

    def get_state_dict(self):
        assert set(self.optimizers)==set(self.parameters)
        fields={name:ttml.NamedParameters() for name in ['master_weights','exp_avg','exp_avg_sq']}
        scalars=None
        for name,optimizer in self.optimizers.items():
            state=optimizer.get_state_dict()
            current={key:value for key,value in state.items() if not isinstance(value,ttml.NamedParameters)}
            decay=current.pop('weight_decay')
            assert decay==self.weight_decay[name]
            if scalars is None:scalars=current
            else:assert scalars==current
            for field in fields:fields[field][name]=state[field][name]
        assert scalars['steps']==self.steps
        scalars['weight_decay']=max(self.weight_decay.values())
        if len(set(self.weight_decay.values()))>1:scalars['parameter_weight_decay']=dict(self.weight_decay)
        return {**scalars,**fields}

    def save(self,stream,header=None):
        state=self.get_state_dict()
        scalars={key:value for key,value in state.items() if not isinstance(value,ttml.NamedParameters)}
        names=sorted(self.parameters)
        pickle.dump({'format':'rdt2-offloaded-adamw-v1','names':names,'scalars':scalars,'initial_lr':self.initial_lr,
                     'max_norm':self.max_norm,'header':header or {}},stream,protocol=5)
        for index,name in enumerate(names):
            visible=self.parameters[name].get_value(ttml.autograd.PreferredPrecision.NATIVE)
            pickle.dump(ttnn.to_torch(visible.cpu()),stream,protocol=5)
            for field in ['master_weights','exp_avg','exp_avg_sq']:
                pickle.dump(ttnn.to_torch(state[field][name].get_value(ttml.autograd.PreferredPrecision.NATIVE)),stream,protocol=5)
            if self.progress is not None:self.progress('checkpoint',index+1,len(names))

    def load(self,stream):
        record=pickle.load(stream)
        assert record['format']=='rdt2-offloaded-adamw-v1' and record['names']==sorted(self.parameters)
        assert record['initial_lr']==self.initial_lr and record['max_norm']==self.max_norm
        saved_decay=record['scalars'].get('parameter_weight_decay',{name:record['scalars']['weight_decay'] for name in self.parameters})
        assert saved_decay==self.weight_decay
        scalars={key:value for key,value in record['scalars'].items() if key!='parameter_weight_decay'}
        assert not self.optimizers
        device=ttml.autograd.AutoContext.get_instance().get_device()
        self.lr=record['scalars']['lr'];self.steps=record['scalars']['steps']
        for index,name in enumerate(record['names']):
            p=self.parameters[name]
            dtype=p.get_value(ttml.autograd.PreferredPrecision.NATIVE).dtype
            visible=pickle.load(stream)
            p.set_value(ttnn.from_torch(visible,dtype=dtype,layout=ttnn.TILE_LAYOUT,device=device))
            group=ttml.NamedParameters();group[name]=p
            optimizer=ttml.optimizers.AdamWFullPrecision(group,
                ttml.optimizers.AdamWFullPrecisionConfig.make(lr=self.lr,beta1=0.9,beta2=0.999,epsilon=1e-8,weight_decay=self.weight_decay[name]))
            state=optimizer.get_state_dict()
            for field in ['master_weights','exp_avg','exp_avg_sq']:
                data=pickle.load(stream)
                state[field][name].set_value(ttnn.from_torch(data,dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT))
            state.update(scalars);state['weight_decay']=self.weight_decay[name];optimizer.set_state_dict(state)
            self.optimizers[name]=optimizer
            if self.progress is not None:self.progress('restore',index+1,len(record['names']))
        return record['header']
