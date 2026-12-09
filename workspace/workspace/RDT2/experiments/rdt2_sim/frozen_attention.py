"""Frozen-only native TTNN attention candidate; no training adjoints or defaults."""
import math
import ttnn
import ttml
from tenstorrent.ttml_ops import Chunk
from tenstorrent.ttml_qwen_vision import VisionHeads,VisionRoPE
from tenstorrent.ttml_qwen_language import TextRoPE
from tenstorrent.sfpu_swiglu import FusedSwiGLU
from experiments.rdt2_sim.frozen_matrix_core import MatrixCoreFrozenVision,MatrixCoreFrozenLanguage


def attend(q,k,v,mask):
    assert ttml.autograd.AutoContext.get_instance().get_gradient_mode()==ttml.autograd.GradMode.DISABLED
    values=[x.get_value(ttml.autograd.PreferredPrecision.NATIVE) for x in [q,k,v]]
    assert all(x.dtype==ttnn.bfloat16 for x in values)
    width=values[0].shape[-1];extra=(-width)%32
    if extra:values=[ttnn.pad(x,[(0,0),(0,0),(0,0),(0,extra)],value=0.) for x in values]
    additive=ttnn.typecast(ttnn.multiply(ttnn.subtract(mask,1.),1e9),ttnn.bfloat16)
    config=ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,fp32_dest_acc_en=True,packer_l1_acc=False)
    program=ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(8,8),q_chunk_size=32,k_chunk_size=32,exp_approx_mode=False)
    output=ttnn.transformer.scaled_dot_product_attention(*values,attn_mask=additive,is_causal=False,
        scale=1/math.sqrt(width),compute_kernel_config=config,program_config=program)
    # Original VisionSDPA explicitly zeroes rows with no allowed keys. Finite
    # masked logits keep the stock softmax defined; preserve those zero rows.
    valid=ttnn.typecast(ttnn.max(mask,dim=3,keepdim=True),ttnn.bfloat16)
    output=ttnn.multiply(output,valid)
    if extra:output=ttnn.slice(output,(0,0,0,0),(*tuple(output.shape)[:3],width))
    return ttml.autograd.create_tensor(output,False)


class MatrixCoreAttentionVision(MatrixCoreFrozenVision):
    def block(self,x,unused_mask,layer,rotations,masks):
        prefix=f'blocks.{layer}'
        norm=self.norm(x,prefix+'.norm1')
        q,k,v=Chunk.apply(self.linear(norm,prefix+'.attn.qkv'),3)
        q,k,v=[VisionHeads.apply(value,self.config.num_heads) for value in [q,k,v]]
        q,k=[VisionRoPE.apply(value,*rotations) for value in [q,k]]
        attention=attend(q,k,v,masks[int(layer in self.config.fullatt_block_indexes)])
        x=x+self.linear(VisionHeads.apply(attention,self.config.num_heads,True),prefix+'.attn.proj')
        norm=self.norm(x,prefix+'.norm2')
        gate,up=self.linear(norm,prefix+'.mlp.gate_proj'),self.linear(norm,prefix+'.mlp.up_proj')
        hidden=FusedSwiGLU.apply(gate,up,self.swiglu_programs)
        return x+self.linear(hidden,prefix+'.mlp.down_proj')


class MatrixCoreAttentionLanguage(MatrixCoreFrozenLanguage):
    def block(self,x,unused_mask,layer,rotations,mask,return_cache=True,pack_cache=False):
        assert not pack_cache
        prefix=f'model.layers.{layer}'
        norm=self.norm(x,prefix+'.input_layernorm')
        q=VisionHeads.apply(self.linear(norm,prefix+'.self_attn.q_proj'),28)
        k=VisionHeads.apply(self.linear(norm,prefix+'.self_attn.k_proj'),4)
        v=VisionHeads.apply(self.linear(norm,prefix+'.self_attn.v_proj'),4)
        q,k=[TextRoPE.apply(value,*rotations) for value in [q,k]]
        attention=attend(q,k,v,mask)
        x=x+self.linear(VisionHeads.apply(attention,28,True),prefix+'.self_attn.o_proj')
        norm=self.norm(x,prefix+'.post_attention_layernorm')
        gate,up=self.linear(norm,prefix+'.mlp.gate_proj'),self.linear(norm,prefix+'.mlp.up_proj')
        hidden=FusedSwiGLU.apply(gate,up,self.swiglu_programs)
        x=x+self.linear(hidden,prefix+'.mlp.down_proj')
        return (x,(k,v)) if return_cache else x
