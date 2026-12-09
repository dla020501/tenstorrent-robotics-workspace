"""Compensated QK/PV products with FP32 score/softmax intermediates, frozen only."""
import math
import ttnn
import ttml
from tenstorrent.split_high_product import high_product
from tenstorrent.split_matmul import components
from tenstorrent.ttml_ops import Chunk
from tenstorrent.ttml_qwen_vision import VisionHeads,VisionRoPE
from tenstorrent.ttml_qwen_language import TextRoPE
from tenstorrent.sfpu_swiglu import FusedSwiGLU
from experiments.rdt2_sim.precise_frozen_conditioner import PreciseFrozenVision,PreciseFrozenLanguage
from experiments.rdt2_sim.precise_frozen_conditioner import SFPUFrozenVision,SFPUFrozenLanguage


def attend(q,k,v,mask,programs):
    assert ttml.autograd.AutoContext.get_instance().get_gradient_mode()==ttml.autograd.GradMode.DISABLED
    q,k,v=[value.get_value(ttml.autograd.PreferredPrecision.NATIVE) for value in [q,k,v]]
    repeat=q.shape[1]//k.shape[1]
    if repeat!=1:
        shape=tuple(k.shape);expanded=[]
        for value in [k,v]:
            grouped=ttnn.reshape(value,(shape[0]*shape[1],1,shape[2],shape[3]))
            expanded.append(ttnn.reshape(ttnn.repeat(grouped,(1,repeat,1,1)),(shape[0],q.shape[1],shape[2],shape[3])))
        k,v=expanded
    cfg=ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4,math_approx_mode=False,fp32_dest_acc_en=True,packer_l1_acc=False)
    scores=high_product(q,ttnn.transpose(k,-1,-2),cfg)
    scores=ttnn.multiply(scores,1/math.sqrt(q.shape[-1]),fast_and_approximate_mode=False)
    scores=ttnn.where(mask,scores,-1e9)
    maximum=ttnn.max(scores,dim=3,keepdim=True)
    maximum=ttnn.pad(maximum,[(0,0),(0,0),(0,0),(0,k.shape[2]-1)],value=0.)
    flat=(q.shape[0]*q.shape[1]*q.shape[2],k.shape[2])
    probability=ttnn.empty(flat,dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=q.device())
    programs[0](ttnn.reshape(scores,flat),ttnn.reshape(maximum,flat),probability)
    probability=ttnn.reshape(probability,tuple(scores.shape))
    probability=ttnn.multiply(probability,mask,fast_and_approximate_mode=False)
    output=None
    for part in reversed(components(probability)):
        term=high_product(part,v,cfg)
        output=term if output is None else ttnn.add(output,term)
    return ttml.autograd.create_tensor(ttnn.typecast(output,ttnn.bfloat16),False)


class PreciseAttentionVision(PreciseFrozenVision):
    def block(self,x,unused_mask,layer,rotations,masks):
        prefix=f'blocks.{layer}'
        norm=self.norm(x,prefix+'.norm1')
        q,k,v=Chunk.apply(self.linear(norm,prefix+'.attn.qkv'),3)
        q,k,v=[VisionHeads.apply(value,self.config.num_heads) for value in [q,k,v]]
        q,k=[VisionRoPE.apply(value,*rotations) for value in [q,k]]
        attention=attend(q,k,v,masks[int(layer in self.config.fullatt_block_indexes)],self.attention_programs)
        x=x+self.linear(VisionHeads.apply(attention,self.config.num_heads,True),prefix+'.attn.proj')
        norm=self.norm(x,prefix+'.norm2')
        gate,up=self.linear(norm,prefix+'.mlp.gate_proj'),self.linear(norm,prefix+'.mlp.up_proj')
        return x+self.linear(FusedSwiGLU.apply(gate,up,self.swiglu_programs),prefix+'.mlp.down_proj')


class PreciseAttentionLanguage(PreciseFrozenLanguage):
    def block(self,x,unused_mask,layer,rotations,mask,return_cache=True,pack_cache=False):
        assert not pack_cache
        prefix=f'model.layers.{layer}'
        norm=self.norm(x,prefix+'.input_layernorm')
        q=VisionHeads.apply(self.linear(norm,prefix+'.self_attn.q_proj'),28)
        k=VisionHeads.apply(self.linear(norm,prefix+'.self_attn.k_proj'),4)
        v=VisionHeads.apply(self.linear(norm,prefix+'.self_attn.v_proj'),4)
        q,k=[TextRoPE.apply(value,*rotations) for value in [q,k]]
        attention=attend(q,k,v,mask,self.attention_programs[x.get_value(ttml.autograd.PreferredPrecision.NATIVE).shape[-2]])
        x=x+self.linear(VisionHeads.apply(attention,28,True),prefix+'.self_attn.o_proj')
        norm=self.norm(x,prefix+'.post_attention_layernorm')
        gate,up=self.linear(norm,prefix+'.mlp.gate_proj'),self.linear(norm,prefix+'.mlp.up_proj')
        x=x+self.linear(FusedSwiGLU.apply(gate,up,self.swiglu_programs),prefix+'.mlp.down_proj')
        return (x,(k,v)) if return_cache else x


class SFPUPreciseAttentionVision(PreciseAttentionVision):
    linear=SFPUFrozenVision.linear


class SFPUPreciseAttentionLanguage(PreciseAttentionLanguage):
    linear=SFPUFrozenLanguage.linear
