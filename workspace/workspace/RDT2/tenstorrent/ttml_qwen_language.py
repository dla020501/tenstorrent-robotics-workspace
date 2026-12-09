"""Native trainable RDT2-VQ Qwen2.5-VL language and image-token composition.

The original 28-layer architecture and checkpoint names are retained. Raw
token/position metadata is staged explicitly; learned image features, token
embeddings, every decoder layer and KV caches stay on the device.
"""
from pathlib import Path
from functools import partial

import torch
import ttnn
import ttml

from tenstorrent.native_program import NativeProgram
from tenstorrent.sfpu_rms import StreamingRMS
from tenstorrent.ttml_linear import DirectLinear
from tenstorrent.sfpu_swiglu import FusedSwiGLU
from tenstorrent.ttml_lora import LoRAProjection
from tenstorrent.ttml_ops import PreciseGain,Slice,Concat
from tenstorrent.ttml_qwen_vision import VisionSDPA,VisionHeads,rotate_half
from tenstorrent.vision_fp32 import VisionLinear,MatrixWeightGradient,VisionSwiGLU,VisionAdd
from tenstorrent.language_fp32 import FP32Gain,FP32Embedding,embedding_metadata
from tenstorrent.fp32_cross_entropy import FP32CrossEntropy
from tenstorrent.matrix_linear import MatrixLinear


class TextRoPE(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,x,cos,sin):
        value = x.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        assert value.dtype==cos.dtype==sin.dtype and value.dtype in (ttnn.bfloat16,ttnn.float32)
        ctx.save_for_backward(cos,sin)
        # BF16 text Qwen rounds both products before its BF16 sum. The SDK's
        # accurate add/sub flag controls only BF16 rounding and rejects FP32.
        first = ttnn.multiply(value,cos,fast_and_approximate_mode=False)
        second = ttnn.multiply(rotate_half(value),sin,fast_and_approximate_mode=False)
        return ttnn.add(first,second,fast_and_approximate_mode=value.dtype!=ttnn.bfloat16)

    @staticmethod
    def backward(ctx,dy):
        cos,sin = ctx.saved_tensors
        first = ttnn.multiply(dy,cos,fast_and_approximate_mode=False)
        second = rotate_half(ttnn.multiply(dy,sin,fast_and_approximate_mode=False))
        return ttnn.subtract(first,second,fast_and_approximate_mode=dy.dtype!=ttnn.bfloat16)


class ImageTokens(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,text,vision,mask,image_lookup,image_positions):
        value = text.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        features = vision.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        ctx.vision_dtype=features.dtype
        placed = ttnn.gather(features,dim=2,index=image_lookup)
        if placed.dtype!=value.dtype:placed=ttnn.typecast(placed,value.dtype)
        ctx.save_for_backward(mask,image_positions)
        return ttnn.where(mask,placed,value)

    @staticmethod
    def backward(ctx,dy):
        mask,positions = ctx.saved_tensors
        text = ttnn.where(mask,0.0,dy)
        vision = ttnn.gather(dy,dim=2,index=positions)
        if vision.dtype!=ctx.vision_dtype:vision=ttnn.typecast(vision,ctx.vision_dtype)
        return text,vision


class TTMLQwenLanguage:
    def __init__(self,config,weights,compute_dtype=ttnn.bfloat16):
        self.config = config
        assert compute_dtype in (ttnn.bfloat16,ttnn.float32)
        self.compute_dtype=compute_dtype;self.fp32_programs={};self.embedding_info=None
        cfg = config.text_config
        assert (cfg.hidden_size,cfg.num_attention_heads,cfg.num_key_value_heads,cfg.num_hidden_layers) == (3584,28,4,28)
        assert not cfg.use_sliding_window and cfg.hidden_act == 'silu' and cfg.rms_norm_eps == 1e-6
        self.parameters = ttml.NamedParameters()
        self.adapters = None
        self.gradient_store = None
        self.original_shapes = {name:tuple(value.shape) for name,value in weights.items()}
        for name,value in weights.items():
            assert value.ndim in (1,2)
            shape = (1,1,1,value.shape[0]) if value.ndim == 1 else (1,1,*value.shape)
            tensor = ttml.autograd.Tensor.from_numpy(value.float().reshape(shape).numpy(),ttnn.TILE_LAYOUT,ttnn.bfloat16)
            tensor.set_requires_grad(True)
            self.parameters[name] = tensor
        root = Path('outputs/tenstorrent/fusion_compile')
        self.swiglu_programs = {}
        self.gain_programs = {(rows,width):NativeProgram(root/f'bf16_column_sum_{rows}_{width}.json')
                              for rows in [416,448] for width in [3584,512]}
        self.attention_programs = {rows:tuple(NativeProgram(root/f'fp32_softmax_{name}_{28*rows}_{rows}.json')
                    for name in ['forward','backward']) for rows in [416,448]}
        self.trace = {}

    def linear(self,x,prefix):
        bias = self.parameters[prefix+'.bias'] if prefix+'.bias' in self.parameters else None
        if self.compute_dtype==ttnn.float32:
            assert self.adapters is None
            projection=VisionLinear if prefix=='lm_head' else MatrixLinear
            return projection.apply(x,self.parameters[prefix+'.weight'],bias,self.fp32_programs)
        if self.adapters is not None and prefix in self.adapters.indices:
            a,b = [self.adapters.parameters[prefix+suffix] for suffix in ['.lora_A.weight','.lora_B.weight']]
            return LoRAProjection.apply(x,self.parameters[prefix+'.weight'],bias,a,b,
                *self.adapters.mask(x.get_value(ttml.autograd.PreferredPrecision.NATIVE),prefix))
        return DirectLinear.apply(x,self.parameters[prefix+'.weight'],bias,self.gain_programs)

    def norm(self,x,prefix):
        if self.compute_dtype==ttnn.float32:
            return FP32Gain.apply(StreamingRMS.apply(x,self.config.text_config.rms_norm_eps),
                self.parameters[prefix+'.weight'],self.fp32_programs)
        return PreciseGain.apply(StreamingRMS.apply(x,self.config.text_config.rms_norm_eps),
                                 self.parameters[prefix+'.weight'],self.gain_programs)

    def prepare_inputs(self,metadata):
        raw = metadata['raw_inputs']
        ids = raw['input_ids']
        assert ids.ndim == 2 and ids.shape[0] == 1
        length = ids.shape[-1]
        padded = 32*((length+31)//32)
        assert padded in self.attention_programs
        device = ttml.autograd.AutoContext.get_instance().get_device()
        ids = torch.nn.functional.pad(ids,(0,padded-length),value=0).to(torch.uint32)
        tokens = ttml.autograd.Tensor.from_numpy(ids.numpy(),ttnn.ROW_MAJOR_LAYOUT,ttnn.uint32)
        tokens.set_requires_grad(False)
        if self.compute_dtype==ttnn.float32:
            self.embedding_info=embedding_metadata(ids,self.config.text_config.hidden_size,device)
        rotations = []
        for name,padding in [('cos',1),('sin',0)]:
            value = torch.nn.functional.pad(metadata[name],(0,0,0,padded-length),value=padding)
            rotations.append(ttnn.from_torch(value.reshape(1,1,padded,128),dtype=self.compute_dtype,
                                             layout=ttnn.TILE_LAYOUT,device=device))
        key_valid = torch.nn.functional.pad(raw['attention_mask'].bool(),(0,padded-length))
        mask = torch.ones(padded,padded,dtype=torch.bool).tril() & key_valid
        mask = ttnn.from_torch(mask.reshape(1,1,padded,padded).float(),dtype=ttnn.float32,
                               layout=ttnn.TILE_LAYOUT,device=device)
        locations = (raw['input_ids'][0] == self.config.image_token_id).nonzero().flatten()
        assert locations.numel() == int(raw['image_grid_thw'].prod(-1).sum()/4)
        lookup = torch.zeros(padded,dtype=torch.long)
        lookup[locations] = torch.arange(locations.numel())
        image_mask = torch.zeros(padded)
        image_mask[locations] = 1
        image_mask = ttnn.from_torch(image_mask.reshape(1,1,padded,1),dtype=self.compute_dtype,
                                     layout=ttnn.TILE_LAYOUT,device=device)
        image_indices = []
        for index in [lookup,locations]:
            value = index.reshape(1,1,-1,1).expand(1,1,-1,self.config.text_config.hidden_size).contiguous()
            image_indices.append(ttnn.from_torch(value,dtype=ttnn.uint32,layout=ttnn.TILE_LAYOUT,device=device))
        return tokens,rotations,mask,(image_mask,*image_indices),length

    def embed(self,tokens,vision,image_metadata):
        if self.compute_dtype==ttnn.float32:
            assert self.embedding_info is not None
            text=FP32Embedding.apply(tokens,self.parameters['model.embed_tokens.weight'],self.embedding_info,self.fp32_programs)
        else:
            text = ttml.ops.embedding.embedding(tokens,self.parameters['model.embed_tokens.weight'])
        return ImageTokens.apply(text,vision,*image_metadata)

    def block(self,x,unused_mask,layer,rotations,mask,return_cache=True,pack_cache=False):
        prefix = f'model.layers.{layer}'
        norm = self.norm(x,prefix+'.input_layernorm')
        q = VisionHeads.apply(self.linear(norm,prefix+'.self_attn.q_proj'),28)
        k = VisionHeads.apply(self.linear(norm,prefix+'.self_attn.k_proj'),4)
        v = VisionHeads.apply(self.linear(norm,prefix+'.self_attn.v_proj'),4)
        q,k = [TextRoPE.apply(value,*rotations) for value in [q,k]]
        attended = VisionSDPA.apply(q,k,v,mask,self.attention_programs[x.get_value(ttml.autograd.PreferredPrecision.NATIVE).shape[-2]])
        residual=self.linear(VisionHeads.apply(attended,28,True),prefix+'.self_attn.o_proj')
        x=VisionAdd.apply(x,residual,self.fp32_programs) if self.compute_dtype==ttnn.float32 else x+residual
        norm = self.norm(x,prefix+'.post_attention_layernorm')
        gate,up=self.linear(norm,prefix+'.mlp.gate_proj'),self.linear(norm,prefix+'.mlp.up_proj')
        hidden=VisionSwiGLU.apply(gate,up,self.fp32_programs) if self.compute_dtype==ttnn.float32 else FusedSwiGLU.apply(gate,up,self.swiglu_programs)
        residual=self.linear(hidden,prefix+'.mlp.down_proj')
        x=VisionAdd.apply(x,residual,self.fp32_programs) if self.compute_dtype==ttnn.float32 else x+residual
        if pack_cache:
            # The SDK checkpoint runner accepts one tensor. Pack all three
            # differentiable outputs so KV consumers also trigger recompute.
            return Concat.apply(3,x,VisionHeads.apply(k,4,True),VisionHeads.apply(v,4,True))
        return (x,(k,v)) if return_cache else x

    def forward(self,x,rotations,mask,return_cache=False):
        self.trace = {'inputs':x}
        cache = []
        training=ttml.autograd.AutoContext.get_instance().get_gradient_mode()==ttml.autograd.GradMode.ENABLED
        for layer in range(self.config.text_config.num_hidden_layers):
            if training and self.gradient_store is not None:
                x=ttml.autograd.callback(x,partial(self.gradient_store.capture,f'model.layers.{layer}.'))
            if training:
                x = ttml.models.memory_efficient_runner(self.block,x,None,layer,rotations,mask,False,return_cache)
                if return_cache:
                    rows=x.get_value(ttml.autograd.PreferredPrecision.NATIVE).shape[-2]
                    parts=[Slice.apply(x,(0,0,0,start),(1,1,rows,end))
                           for start,end in [(0,3584),(3584,4096),(4096,4608)]]
                    x=parts[0]
                    cache.append(tuple(VisionHeads.apply(value,4) for value in parts[1:]))
            else:
                x,pair = self.block(x,None,layer,rotations,mask)
                cache.append(pair)
            self.trace[f'layer_{layer}'] = x
        if training and self.gradient_store is not None:
            x=ttml.autograd.callback(x,partial(self.gradient_store.capture,'model.norm.'))
        return self.norm(x,'model.norm'),cache

    def last_logits(self,x,length):
        last = Slice.apply(x,(0,0,length-1,0),(1,1,length,self.config.text_config.hidden_size))
        return self.linear(last,'lm_head')

    def causal_loss(self,hidden,labels):
        # Labels/indices are raw input metadata; projection and cross entropy
        # stay on device. Ignored rows have identically zero CE adjoints, so
        # projecting only the contiguous supervised suffix preserves its loss.
        assert labels.ndim == 2 and labels.shape[0] == 1
        shifted = labels[0,1:]
        indices = torch.where(shifted != -100)[0]
        assert indices.numel() and torch.equal(indices,torch.arange(indices[0],indices[-1]+1))
        assert bool((shifted[indices]>=0).all() and (shifted[indices]<self.config.text_config.vocab_size).all())
        selected = Slice.apply(hidden,(0,0,int(indices[0]),0),
            (1,1,int(indices[-1])+1,self.config.text_config.hidden_size))
        if self.gradient_store is not None and ttml.autograd.AutoContext.get_instance().get_gradient_mode()==ttml.autograd.GradMode.ENABLED:
            selected=ttml.autograd.callback(selected,partial(self.gradient_store.capture,'lm_head.'))
        logits = self.linear(selected,'lm_head')
        target = ttml.autograd.Tensor.from_numpy(shifted[indices].reshape(1,-1).to(torch.uint32).numpy(),
                                                  ttnn.ROW_MAJOR_LAYOUT,ttnn.uint32)
        target.set_requires_grad(False)
        loss=FP32CrossEntropy.apply(logits,target,self.fp32_programs) if self.compute_dtype==ttnn.float32 else ttml.ops.loss.cross_entropy_loss(logits,target)
        return loss,logits
