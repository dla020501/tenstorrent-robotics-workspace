"""Frozen conditioner with direct FP32 SFPU projection and attention reductions.

This deliberately trades throughput for arithmetic accuracy. It does not alter
CPU preprocessing, model weights, BF16 layer boundaries or the FM expert.
"""
from tenstorrent.ttml_ops import Chunk
from tenstorrent.ttml_qwen_vision import VisionHeads,VisionRoPE,VisionSDPA
from tenstorrent.ttml_qwen_language import TextRoPE
from tenstorrent.sfpu_swiglu import FusedSwiGLU
from experiments.rdt2_sim.precise_frozen_conditioner import SFPUFrozenVision,SFPUFrozenLanguage


class SFPUAttentionVision(SFPUFrozenVision):
    def block(self,x,unused_mask,layer,rotations,masks):
        prefix=f'blocks.{layer}'
        norm=self.norm(x,prefix+'.norm1')
        q,k,v=Chunk.apply(self.linear(norm,prefix+'.attn.qkv'),3)
        q,k,v=[VisionHeads.apply(value,self.config.num_heads) for value in [q,k,v]]
        q,k=[VisionRoPE.apply(value,*rotations) for value in [q,k]]
        attention=VisionSDPA.apply(q,k,v,masks[int(layer in self.config.fullatt_block_indexes)],self.attention_programs)
        x=x+self.linear(VisionHeads.apply(attention,self.config.num_heads,True),prefix+'.attn.proj')
        norm=self.norm(x,prefix+'.norm2')
        gate,up=self.linear(norm,prefix+'.mlp.gate_proj'),self.linear(norm,prefix+'.mlp.up_proj')
        return x+self.linear(FusedSwiGLU.apply(gate,up,self.swiglu_programs),prefix+'.mlp.down_proj')


class SFPUAttentionLanguage(SFPUFrozenLanguage):
    def block(self,x,unused_mask,layer,rotations,mask,return_cache=True,pack_cache=False):
        assert not pack_cache
        prefix=f'model.layers.{layer}'
        norm=self.norm(x,prefix+'.input_layernorm')
        q=VisionHeads.apply(self.linear(norm,prefix+'.self_attn.q_proj'),28)
        k=VisionHeads.apply(self.linear(norm,prefix+'.self_attn.k_proj'),4)
        v=VisionHeads.apply(self.linear(norm,prefix+'.self_attn.v_proj'),4)
        q,k=[TextRoPE.apply(value,*rotations) for value in [q,k]]
        attention=VisionSDPA.apply(q,k,v,mask,self.attention_programs[x.get_value().shape[-2]])
        x=x+self.linear(VisionHeads.apply(attention,28,True),prefix+'.self_attn.o_proj')
        norm=self.norm(x,prefix+'.post_attention_layernorm')
        gate,up=self.linear(norm,prefix+'.mlp.gate_proj'),self.linear(norm,prefix+'.mlp.up_proj')
        x=x+self.linear(FusedSwiGLU.apply(gate,up,self.swiglu_programs),prefix+'.mlp.down_proj')
        return (x,(k,v)) if return_cache else x
