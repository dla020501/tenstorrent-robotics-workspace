"""Trainable Qwen2.5-VL vision tower with native TTML/TTNN arithmetic.

Supports the actual RDT2-VQ 32-block vision architecture. Host preprocessing
supplies only raw pixels, window/permutation indices and RoPE metadata.
No weights or learned activations leave the device during forward/backward.
"""
import math
from functools import partial
from pathlib import Path

import torch
import ttnn
import ttml

from tenstorrent.native_program import NativeProgram
from tenstorrent.ttml_attention import matmul_sfpu
from tenstorrent.ttml_linear import DirectLinear
from tenstorrent.sfpu_swiglu import FusedSwiGLU
from tenstorrent.ttml_lora import LoRAProjection
from tenstorrent.ttml_ops import Chunk, Slice, PreciseRMS, PreciseGain
from tenstorrent.vision_fp32 import VisionLinear,VisionNorm,VisionSwiGLU,VisionAdd,VisionGELU


class VisionHeads(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,x,heads,inverse=False):
        value = x.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        ctx.original_shape = tuple(value.shape)
        ctx.inverse = inverse
        ctx.heads = heads
        if inverse:
            value = ttnn.permute(value,(0,2,1,3))
            value = ttnn.to_layout(value,ttnn.ROW_MAJOR_LAYOUT)
            value = ttnn.reshape(value,(1,1,ctx.original_shape[2],heads*ctx.original_shape[3]))
        else:
            value = ttnn.to_layout(value,ttnn.ROW_MAJOR_LAYOUT)
            value = ttnn.reshape(value,(1,ctx.original_shape[2],heads,ctx.original_shape[3]//heads))
            value = ttnn.permute(value,(0,2,1,3))
        return ttnn.to_layout(value,ttnn.TILE_LAYOUT)

    @staticmethod
    def backward(ctx,dy):
        if ctx.inverse:
            value = ttnn.to_layout(dy,ttnn.ROW_MAJOR_LAYOUT)
            value = ttnn.reshape(value,(1,ctx.original_shape[2],ctx.heads,ctx.original_shape[3]))
            value = ttnn.permute(value,(0,2,1,3))
        else:
            value = ttnn.to_layout(ttnn.permute(dy,(0,2,1,3)),ttnn.ROW_MAJOR_LAYOUT)
            value = ttnn.reshape(value,ctx.original_shape)
        return ttnn.to_layout(value,ttnn.TILE_LAYOUT)


def rotate_half(value):
    # Rotate the two logical halves, excluding physical tile padding.
    shape = tuple(value.shape)
    value = ttnn.to_layout(value,ttnn.ROW_MAJOR_LAYOUT)
    first = ttnn.slice(value,(0,0,0,0),shape[:-1]+(shape[-1]//2,))
    second = ttnn.slice(value,(0,0,0,shape[-1]//2),shape)
    return ttnn.to_layout(ttnn.concat([ttnn.neg(second),first],dim=3),ttnn.TILE_LAYOUT)


class VisionRoPE(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,x,cos,sin):
        original=x.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        ctx.dtype=original.dtype
        value = ttnn.typecast(original,ttnn.float32)
        ctx.save_for_backward(cos,sin)
        return ttnn.typecast(ttnn.add(ttnn.multiply(value,cos,fast_and_approximate_mode=False),
            ttnn.multiply(rotate_half(value),sin,fast_and_approximate_mode=False)),ctx.dtype)

    @staticmethod
    def backward(ctx,dy):
        cos,sin = ctx.saved_tensors
        value = ttnn.typecast(dy,ttnn.float32)
        return ttnn.typecast(ttnn.subtract(ttnn.multiply(value,cos,fast_and_approximate_mode=False),
            rotate_half(ttnn.multiply(value,sin,fast_and_approximate_mode=False))),ctx.dtype)


class VisionSDPA(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,mask,programs):
        ctx.dtype=q.get_value(ttml.autograd.PreferredPrecision.NATIVE).dtype
        q,k,v = [ttnn.typecast(x.get_value(ttml.autograd.PreferredPrecision.NATIVE),ttnn.float32) for x in [q,k,v]]
        ctx.key_shape = tuple(k.shape)
        ctx.repeat = q.shape[1]//k.shape[1]
        assert q.shape[1] % k.shape[1] == 0
        if ctx.repeat != 1:
            expanded = []
            for tensor in [k,v]:
                grouped = ttnn.reshape(tensor,(k.shape[0]*k.shape[1],1,k.shape[2],k.shape[3]))
                expanded.append(ttnn.reshape(ttnn.repeat(grouped,(1,ctx.repeat,1,1)),
                    (q.shape[0],q.shape[1],k.shape[2],k.shape[3])))
            k,v = expanded
        ctx.scale = 1/math.sqrt(q.shape[-1])
        ctx.shape = (q.shape[0]*q.shape[1]*q.shape[2],k.shape[2])
        ctx.programs = programs
        scores = matmul_sfpu(q,k,None,transpose_b=True)
        scores = ttnn.multiply(scores,ctx.scale,fast_and_approximate_mode=False)
        scores = ttnn.where(mask,scores,-1e9)
        maximum = ttnn.max(scores,dim=3,keepdim=True)
        maximum = ttnn.pad(maximum,[(0,0),(0,0),(0,0),(0,k.shape[2]-1)],value=0.0)
        probability = ttnn.empty(ctx.shape,dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,
                                 device=q.device(),memory_config=ttnn.DRAM_MEMORY_CONFIG)
        programs[0](ttnn.reshape(scores,ctx.shape),ttnn.reshape(maximum,ctx.shape),probability)
        probability = ttnn.reshape(probability,tuple(scores.shape))
        probability = ttnn.multiply(probability,mask,fast_and_approximate_mode=False)
        ctx.save_for_backward(q,k,v,probability)
        return ttnn.typecast(matmul_sfpu(probability,v,None),ctx.dtype)

    @staticmethod
    def backward(ctx,dy):
        q,k,v,p = ctx.saved_tensors
        dy = ttnn.typecast(dy,ttnn.float32)
        dp = matmul_sfpu(dy,v,None,transpose_b=True)
        ds = ttnn.empty(ctx.shape,dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,
                        device=q.device(),memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ctx.programs[1](ttnn.reshape(p,ctx.shape),ttnn.reshape(dp,ctx.shape),ds)
        ds = ttnn.multiply(ttnn.reshape(ds,tuple(p.shape)),ctx.scale,fast_and_approximate_mode=False)
        gradients = [matmul_sfpu(ds,k,None),matmul_sfpu(ds,q,None,transpose_a=True),
                     matmul_sfpu(p,dy,None,transpose_a=True)]
        result = []
        for index,gradient in enumerate(gradients):
            if index and ctx.repeat != 1:
                batch,groups,length,width = ctx.key_shape
                # Math SDPA's internal GQA sums repeated-head adjoints in
                # FP32 before casting the original KV input gradients.
                grouped = ttnn.reshape(gradient,(batch*groups,ctx.repeat,length,width))
                total = ttnn.slice(grouped,(0,0,0,0),(batch*groups,1,length,width))
                for head in range(1,ctx.repeat):
                    total = ttnn.add(total,ttnn.slice(grouped,(0,head,0,0),(batch*groups,head+1,length,width)))
                gradient = ttnn.reshape(total,ctx.key_shape)
            result.append(ttnn.typecast(gradient,ctx.dtype))
        return tuple(result)


class VisionPermutation(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,x,index,inverse):
        ctx.save_for_backward(inverse)
        return ttnn.gather(x.get_value(ttml.autograd.PreferredPrecision.NATIVE),dim=2,index=index)

    @staticmethod
    def backward(ctx,dy):
        inverse, = ctx.saved_tensors
        return ttnn.gather(dy,dim=2,index=inverse)


class TTMLQwenVision:
    def __init__(self,config,weights,dtype=ttnn.bfloat16):
        assert dtype in (ttnn.bfloat16,ttnn.float32)
        self.dtype=dtype
        self.fp32_programs={}
        self.config = config
        assert config.hidden_size == 1280 and config.num_heads == 16 and config.depth == 32
        assert config.hidden_act == 'silu' and config.spatial_merge_size == 2
        self.parameters = ttml.NamedParameters()
        self.adapters = None
        self.gradient_store = None
        root = Path('outputs/tenstorrent/fusion_compile')
        self.norm_programs = {(1536,1280):tuple(NativeProgram(root/f'{name}_1536_1280.json')
                for name in ['bf16_rms_forward','bf16_rms_backward'])}
        assert all(program.program['epsilon'] == 0.000001 for program in self.norm_programs[(1536,1280)])
        self.gain_programs = {shape:NativeProgram(root/f'bf16_column_sum_{shape[0]}_{shape[1]}.json')
                             for shape in [(1536,1280),(1536,3840),(1536,3424),(384,5120),(384,3584)]}
        self.swiglu_programs = {}
        self.attention_programs = tuple(NativeProgram(root/f'fp32_softmax_{name}_24576_1536.json')
                for name in ['forward','backward'])
        self.original_shapes = {name:tuple(value.shape) for name,value in weights.items()}
        for name,value in weights.items():
            if name == 'patch_embed.proj.weight':
                value = value.reshape(config.hidden_size,-1)
            shape = (1,1,1,value.shape[0]) if value.ndim == 1 else (1,1,*value.shape)
            tensor = ttml.autograd.Tensor.from_numpy(value.float().reshape(shape).numpy(),ttnn.TILE_LAYOUT,dtype)
            tensor.set_requires_grad(True)
            self.parameters[name] = tensor
        self.trace = {}

    def linear(self,x,prefix):
        bias = self.parameters[prefix+'.bias'] if prefix+'.bias' in self.parameters else None
        if self.dtype==ttnn.float32:
            assert self.adapters is None
            return VisionLinear.apply(x,self.parameters[prefix+'.weight'],bias,self.fp32_programs)
        if self.adapters is not None and prefix in self.adapters.indices:
            a,b = [self.adapters.parameters[prefix+suffix] for suffix in ['.lora_A.weight','.lora_B.weight']]
            return LoRAProjection.apply(x,self.parameters[prefix+'.weight'],bias,a,b,
                *self.adapters.mask(x.get_value(ttml.autograd.PreferredPrecision.NATIVE),prefix))
        return DirectLinear.apply(x,self.parameters[prefix+'.weight'],bias,self.gain_programs)

    def norm(self,x,prefix):
        if self.dtype==ttnn.float32:
            return VisionNorm.apply(x,self.parameters[prefix+'.weight'],1e-6,self.fp32_programs)
        normalized = PreciseRMS.apply(x,self.norm_programs)
        return PreciseGain.apply(normalized,self.parameters[prefix+'.weight'],self.gain_programs)

    def prepare_inputs(self,pixels,metadata):
        # Raw pixel ordering, RoPE coordinates and attention/permutation masks
        # are input metadata. This method is the explicit host/device boundary.
        length = pixels.shape[0]
        padded = 32*((length+31)//32)
        merge = self.config.spatial_merge_size**2
        window = metadata['window_index']
        pixels = pixels.reshape(-1,merge,pixels.shape[-1])[window].reshape_as(pixels)
        pixels = torch.nn.functional.pad(pixels,(0,0,0,padded-length))
        native_pixels = ttml.autograd.Tensor.from_numpy(pixels.float().reshape(1,1,padded,-1).numpy(),ttnn.TILE_LAYOUT,self.dtype)
        native_pixels.set_requires_grad(True)
        device = ttml.autograd.AutoContext.get_instance().get_device()
        rotations = []
        for name,padding_value in [('cos',1),('sin',0)]:
            values = torch.nn.functional.pad(metadata[name],(0,0,0,padded-length),value=padding_value)
            rotations.append(ttnn.from_torch(values.reshape(1,1,padded,-1),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device))
        masks = []
        for name in ['cu_window_seqlens','cu_seqlens']:
            mask = torch.zeros(1,1,padded,padded)
            boundaries = metadata[name].tolist()
            for start,end in zip(boundaries[:-1],boundaries[1:]):
                mask[:,:,start:end,start:end] = 1
            masks.append(ttnn.from_torch(mask,dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device))
        permutations = []
        for indices in [torch.argsort(window),window]:
            expanded = indices.reshape(1,1,-1,1).expand(1,1,-1,self.config.out_hidden_size).contiguous()
            permutations.append(ttnn.from_torch(expanded,dtype=ttnn.uint32,layout=ttnn.TILE_LAYOUT,device=device))
        return native_pixels,rotations,masks,permutations,length

    def block(self,x,unused_mask,layer,rotations,masks):
        prefix = f'blocks.{layer}'
        norm = self.norm(x,prefix+'.norm1')
        q,k,v = Chunk.apply(self.linear(norm,prefix+'.attn.qkv'),3)
        q,k,v = [VisionHeads.apply(value,self.config.num_heads) for value in [q,k,v]]
        q,k = [VisionRoPE.apply(value,*rotations) for value in [q,k]]
        mask = masks[int(layer in self.config.fullatt_block_indexes)]
        attention = VisionSDPA.apply(q,k,v,mask,self.attention_programs)
        residual=self.linear(VisionHeads.apply(attention,self.config.num_heads,True),prefix+'.attn.proj')
        x = VisionAdd.apply(x,residual,self.fp32_programs) if self.dtype==ttnn.float32 else x+residual
        norm = self.norm(x,prefix+'.norm2')
        gate,up=self.linear(norm,prefix+'.mlp.gate_proj'),self.linear(norm,prefix+'.mlp.up_proj')
        hidden=VisionSwiGLU.apply(gate,up,self.fp32_programs) if self.dtype==ttnn.float32 else FusedSwiGLU.apply(gate,up,self.swiglu_programs)
        residual=self.linear(hidden,prefix+'.mlp.down_proj')
        return VisionAdd.apply(x,residual,self.fp32_programs) if self.dtype==ttnn.float32 else x+residual

    def forward(self,pixels,rotations,masks,permutations,length):
        training=ttml.autograd.AutoContext.get_instance().get_gradient_mode()==ttml.autograd.GradMode.ENABLED
        if training and self.gradient_store is not None:
            pixels=ttml.autograd.callback(pixels,partial(self.gradient_store.capture,'visual.patch_embed.'))
        x = self.linear(pixels,'patch_embed.proj')
        self.trace = {'patch':x}
        for layer in range(self.config.depth):
            if training and self.gradient_store is not None:
                x=ttml.autograd.callback(x,partial(self.gradient_store.capture,f'visual.blocks.{layer}.'))
            if training:
                x = ttml.models.memory_efficient_runner(self.block,x,None,layer,rotations,masks)
            else:
                x = self.block(x,None,layer,rotations,masks)
            self.trace[f'block_{layer}'] = x
        if training and self.gradient_store is not None:
            x=ttml.autograd.callback(x,partial(self.gradient_store.capture,'visual.merger.'))
        x = self.norm(x,'merger.ln_q')
        x = Slice.apply(x,(0,0,0,0),(1,1,length,self.config.hidden_size))
        # Preserve each contiguous four-patch group while removing tile padding.
        x = VisionMerge.apply(x,self.config.hidden_size*self.config.spatial_merge_size**2)
        x = self.linear(x,'merger.mlp.0')
        # BF16 GELU also needs FP32 intermediates and one final BF16 rounding.
        x = VisionGELU.apply(x)
        x = self.linear(x,'merger.mlp.2')
        return VisionPermutation.apply(x,*permutations)


class VisionMerge(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,x,width):
        value = x.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        ctx.shape = tuple(value.shape)
        value = ttnn.reshape(ttnn.to_layout(value,ttnn.ROW_MAJOR_LAYOUT),(1,1,-1,width))
        return ttnn.to_layout(value,ttnn.TILE_LAYOUT)

    @staticmethod
    def backward(ctx,dy):
        return ttnn.to_layout(ttnn.reshape(ttnn.to_layout(dy,ttnn.ROW_MAJOR_LAYOUT),ctx.shape),ttnn.TILE_LAYOUT)
