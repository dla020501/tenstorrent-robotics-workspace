"""Native autoregressive Qwen VQ decoding with retained per-layer K/V.

One live token occupies row zero of a 32-row tile for the existing RMS/FFN
kernels. Attention retains the qualified 448 bucket throughout a request,
with only the new query row enabled. Prefix K/V and image features remain on NPU; only next-token IDs
cross to host as control/input metadata. No learned host arithmetic.
"""
import json
from pathlib import Path
import torch
import ttnn
import ttml
from ttml.common.utils import no_grad
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLRotaryEmbedding

from tenstorrent.qwen_metadata import prepare_metadata
from tenstorrent.sfpu_linear import linear
from tenstorrent.sfpu_rms import rms
from tenstorrent.sfpu_swiglu import swiglu
from tenstorrent.ttml_qwen_vision import VisionSDPA,rotate_half
from tenstorrent.vision_fp32 import VisionAdd,VisionSwiGLU
from tenstorrent.language_fp32 import FP32Embedding,embedding_metadata


def repetition_scores(logits,input_ids,penalty):
    """Apply the checkpoint's repetition penalty once, including prompt IDs."""
    assert tuple(logits.shape)[:3]==(1,1,1) and penalty>0
    assert input_ids.device.type=='cpu' and input_ids.ndim==2 and input_ids.shape[0]==1
    values=ttnn.typecast(logits,ttnn.float32) if logits.dtype!=ttnn.float32 else logits
    if penalty==1.0:return values
    vocab=values.shape[-1]
    assert bool(((input_ids>=0)&(input_ids<vocab)).all())
    mask=torch.zeros((1,1,1,vocab),dtype=torch.float32)
    mask[...,input_ids.reshape(-1)]=1.0
    mask=ttnn.from_torch(mask,dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=values.device())
    adjusted=ttnn.where(ttnn.lt(values,0.0),ttnn.multiply(values,penalty),ttnn.multiply(values,1.0/penalty))
    return ttnn.where(mask,adjusted,values)


class NativeQwenDecode:
    def __init__(self,conditioner):
        assert conditioner.vision.adapters is None and conditioner.language.adapters is None
        self.model=conditioner
        self.language=conditioner.language
        self.cache=[];self.raw=None;self.hidden=None
        self.programs={};self.features=None
        generation=json.loads(Path('/data/s2/minseok/rdt2-assets/rdt2_vq/generation_config.json').read_text())
        self.repetition_penalty=float(generation.get('repetition_penalty',1.0))

    def project(self,x,name):
        if self.language.compute_dtype==ttnn.float32:
            value=ttml.autograd.create_tensor(x,False)
            return self.language.linear(value,name).get_value(ttml.autograd.PreferredPrecision.NATIVE)
        weight=self.language.parameters[name+'.weight'].get_value(ttml.autograd.PreferredPrecision.NATIVE)
        bias=self.language.parameters[name+'.bias'].get_value(ttml.autograd.PreferredPrecision.NATIVE) if name+'.bias' in self.language.parameters else None
        return linear(x,weight,bias)

    def normalize(self,x,name):
        if self.language.compute_dtype==ttnn.float32:
            value=ttml.autograd.create_tensor(x,False)
            return self.language.norm(value,name).get_value(ttml.autograd.PreferredPrecision.NATIVE)
        normalized,_=rms(x,self.model.config.text_config.rms_norm_eps)
        gain=self.language.parameters[name+'.weight'].get_value(ttml.autograd.PreferredPrecision.NATIVE)
        return ttnn.multiply(normalized,gain,fast_and_approximate_mode=False)

    def residual(self,x,update):
        if self.language.compute_dtype==ttnn.float32:
            values=[ttml.autograd.create_tensor(value,False) for value in [x,update]]
            return VisionAdd.apply(*values,self.language.fp32_programs).get_value(ttml.autograd.PreferredPrecision.NATIVE)
        return ttnn.add(x,update,fast_and_approximate_mode=False)

    def gated(self,gate,up):
        if self.language.compute_dtype==ttnn.float32:
            values=[ttml.autograd.create_tensor(value,False) for value in [gate,up]]
            return VisionSwiGLU.apply(*values,self.language.fp32_programs).get_value(ttml.autograd.PreferredPrecision.NATIVE)
        return swiglu(gate,up,self.programs)[0]

    def heads(self,x,count,inverse=False):
        shape=tuple(x.shape)
        if inverse:
            x=ttnn.to_layout(ttnn.permute(x,(0,2,1,3)),ttnn.ROW_MAJOR_LAYOUT)
            return ttnn.to_layout(ttnn.reshape(x,(1,1,shape[2],count*shape[3])),ttnn.TILE_LAYOUT)
        x=ttnn.to_layout(x,ttnn.ROW_MAJOR_LAYOUT)
        x=ttnn.reshape(x,(1,shape[2],count,shape[3]//count))
        return ttnn.to_layout(ttnn.permute(x,(0,2,1,3)),ttnn.TILE_LAYOUT)

    def prefill(self,raw):
        assert raw['input_ids'].shape[0]==1
        length=raw['input_ids'].shape[-1]
        metadata,vision_metadata=prepare_metadata(self.model.config,raw,
            language_dtype=torch.float32 if self.language.compute_dtype==ttnn.float32 else torch.bfloat16)
        self.next_position=metadata['position_ids'][:,:,-1:]+1
        # A fixed request bucket preserves the softmax reduction geometry as
        # tokens are appended. Switching 416 -> 448 changes BF16 trajectories.
        padding=448-length
        assert padding>=0
        padded=dict(raw)
        for name in ['input_ids','attention_mask','mm_token_type_ids']:
            padded[name]=torch.nn.functional.pad(raw[name],(0,padding),value=0)
        metadata['raw_inputs']=padded
        for name,fill in [('cos',1),('sin',0)]:
            metadata[name]=torch.nn.functional.pad(metadata[name],(0,0,0,padding),value=fill)
        with no_grad():
            vision_inputs=self.model.vision.prepare_inputs(raw['pixel_values'].bfloat16(),vision_metadata)
            features=self.model.vision.forward(*vision_inputs)
            tokens,rotations,mask,image_metadata,_=self.language.prepare_inputs(metadata)
            embedded=self.language.embed(tokens,features,image_metadata)
            hidden,cache=self.language.forward(embedded,rotations,mask,True)
        self.raw=dict(raw);self.length=length
        self.hidden=ttnn.slice(hidden.get_value(ttml.autograd.PreferredPrecision.NATIVE),(0,0,length-1,0),(1,1,length,3584))
        self.cache=[tuple(p.get_value(ttml.autograd.PreferredPrecision.NATIVE) for p in pair) for pair in cache]
        self.features=features
        assert len(self.cache)==28
        self.model.vision.trace.clear();self.language.trace.clear()
        return self.logits()

    def logits(self):
        # Custom TTML Functions register nodes whenever grad mode is enabled,
        # even for frozen inputs. Retaining each FP32 LM-head cast exhausts DRAM.
        with no_grad():
            return self.project(self.hidden,'lm_head')

    def append(self,token):
        assert isinstance(token,int) and 0<=token<self.model.config.text_config.vocab_size
        assert self.raw is not None and self.length<448
        raw=dict(self.raw)
        raw['input_ids']=torch.cat([raw['input_ids'],torch.tensor([[token]],dtype=raw['input_ids'].dtype)],dim=1)
        raw['attention_mask']=torch.cat([raw['attention_mask'],torch.ones(1,1,dtype=raw['attention_mask'].dtype)],dim=1)
        raw['mm_token_type_ids']=torch.cat([raw['mm_token_type_ids'],torch.zeros(1,1,dtype=raw['mm_token_type_ids'].dtype)],dim=1)
        host_dtype=torch.float32 if self.language.compute_dtype==ttnn.float32 else torch.bfloat16
        cos,sin=Qwen2_5_VLRotaryEmbedding(self.model.config.text_config)(torch.empty((),dtype=host_dtype),self.next_position)
        text={'cos':cos,'sin':sin}
        device=ttml.autograd.AutoContext.get_instance().get_device()
        length=self.length+1;padded=448
        ids=torch.zeros(1,32,dtype=torch.uint32);ids[0,0]=token
        native_ids=ttml.autograd.Tensor.from_numpy(ids.numpy(),ttnn.ROW_MAJOR_LAYOUT,ttnn.uint32)
        native_ids.set_requires_grad(False)
        rotations=[]
        for name,fill in [('cos',1.0),('sin',0.0)]:
            value=torch.full((1,1,32,128),fill,dtype=host_dtype)
            value[:,:,0,:]=text[name][:,-1,:]
            rotations.append(ttnn.from_torch(value,dtype=self.language.compute_dtype,layout=ttnn.TILE_LAYOUT,device=device))
        mask=torch.zeros(1,1,padded,padded);mask[:,:,0,:length]=1
        mask=ttnn.from_torch(mask,dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
        with no_grad():
            weight=self.language.parameters['model.embed_tokens.weight']
            if self.language.compute_dtype==ttnn.float32:
                metadata=embedding_metadata(ids,self.model.config.text_config.hidden_size,device)
                x=FP32Embedding.apply(native_ids,weight,metadata,self.language.fp32_programs).get_value(ttml.autograd.PreferredPrecision.NATIVE)
            else:x=ttml.ops.embedding.embedding(native_ids,weight).get_value(ttml.autograd.PreferredPrecision.NATIVE)
            updated=[]
            for layer in range(28):
                prefix=f'model.layers.{layer}'
                normalized=self.normalize(x,prefix+'.input_layernorm')
                q=self.heads(self.project(normalized,prefix+'.self_attn.q_proj'),28)
                k=self.heads(self.project(normalized,prefix+'.self_attn.k_proj'),4)
                v=self.heads(self.project(normalized,prefix+'.self_attn.v_proj'),4)
                rotated=[]
                for value in [q,k]:
                    first=ttnn.multiply(value,rotations[0],fast_and_approximate_mode=False)
                    second=ttnn.multiply(rotate_half(value),rotations[1],fast_and_approximate_mode=False)
                    rotated.append(ttnn.add(first,second,fast_and_approximate_mode=self.language.compute_dtype==ttnn.float32))
                q,k=rotated
                pair=[]
                for old,new in zip(self.cache[layer],[k,v]):
                    old=ttnn.slice(old,(0,0,0,0),(1,4,self.length,128))
                    new=ttnn.slice(new,(0,0,0,0),(1,4,1,128))
                    joined=ttnn.concat([ttnn.to_layout(old,ttnn.ROW_MAJOR_LAYOUT),ttnn.to_layout(new,ttnn.ROW_MAJOR_LAYOUT)],dim=2)
                    joined=ttnn.to_layout(joined,ttnn.TILE_LAYOUT)
                    if length!=padded:joined=ttnn.pad(joined,[(0,0),(0,0),(0,padded-length),(0,0)],value=0.0)
                    pair.append(joined)
                updated.append(tuple(pair))
                query=ttnn.pad(q,[(0,0),(0,0),(0,padded-32),(0,0)],value=0.0)
                wrapped=[ttml.autograd.create_tensor(t,False) for t in [query,*pair]]
                attention=VisionSDPA.apply(*wrapped,mask,self.language.attention_programs[padded]).get_value(ttml.autograd.PreferredPrecision.NATIVE)
                attention=ttnn.slice(attention,(0,0,0,0),(1,28,32,128))
                x=self.residual(x,self.project(self.heads(attention,28,True),prefix+'.self_attn.o_proj'))
                normalized=self.normalize(x,prefix+'.post_attention_layernorm')
                hidden=self.gated(self.project(normalized,prefix+'.mlp.gate_proj'),self.project(normalized,prefix+'.mlp.up_proj'))
                x=self.residual(x,self.project(hidden,prefix+'.mlp.down_proj'))
            x=self.normalize(x,'model.norm')
        self.hidden=ttnn.slice(x,(0,0,0,0),(1,1,1,3584))
        self.cache=updated;self.raw=raw;self.length=length
        self.next_position=self.next_position+1
        return self.logits()

    def greedy(self,raw,count=27):
        assert 0<count and raw['input_ids'].shape[-1]+count-1<=448
        logits=self.prefill(raw);native_ids=[];host_ids=[]
        for index in range(count):
            scores=repetition_scores(logits,self.raw['input_ids'],self.repetition_penalty)
            chosen=ttnn.argmax(ttnn.to_layout(scores,ttnn.ROW_MAJOR_LAYOUT),dim=-1,keepdim=True)
            native_ids.append(chosen)
            token=int(ttnn.to_torch(chosen).reshape(-1)[0]);host_ids.append(token)
            if index+1<count:logits=self.append(token)
        return ttnn.concat(native_ids,dim=3),host_ids
