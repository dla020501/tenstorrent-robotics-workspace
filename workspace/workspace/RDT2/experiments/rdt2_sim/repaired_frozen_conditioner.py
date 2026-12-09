"""Frozen Qwen repair: precise projections/attention plus FP32 GELU intermediates.

The public checkpoint and BF16 module boundaries are unchanged. GELU evaluates
in FP32 and rounds once at its BF16 output, matching the original CPU operator.
"""
import ttnn
import ttml
from tenstorrent.ttml_ops import Slice
from tenstorrent.ttml_qwen_vision import VisionMerge,VisionPermutation
from experiments.rdt2_sim.precise_frozen_attention import SFPUPreciseAttentionVision,SFPUPreciseAttentionLanguage
from experiments.rdt2_sim.sfpu_frozen_attention import SFPUAttentionVision,SFPUAttentionLanguage


class RepairedFrozenVision(SFPUPreciseAttentionVision):
    def forward(self,pixels,rotations,masks,permutations,length):
        assert ttml.autograd.AutoContext.get_instance().get_gradient_mode()==ttml.autograd.GradMode.DISABLED
        assert all(not parameter.get_requires_grad() for parameter in self.parameters.values())
        x=self.linear(pixels,'patch_embed.proj');self.trace={'patch':x}
        for layer in range(self.config.depth):
            x=self.block(x,None,layer,rotations,masks);self.trace[f'block_{layer}']=x
        x=self.norm(x,'merger.ln_q')
        x=Slice.apply(x,(0,0,0,0),(1,1,length,self.config.hidden_size))
        x=VisionMerge.apply(x,self.config.hidden_size*self.config.spatial_merge_size**2)
        x=self.linear(x,'merger.mlp.0')
        value=ttnn.typecast(x.get_value(ttml.autograd.PreferredPrecision.NATIVE),ttnn.float32)
        value=ttnn.gelu(value,variant=ttnn.GeluVariant.Accurate)
        x=ttml.autograd.create_tensor(ttnn.typecast(value,ttnn.bfloat16),False)
        x=self.linear(x,'merger.mlp.2')
        return VisionPermutation.apply(x,*permutations)


class RepairedFrozenLanguage(SFPUPreciseAttentionLanguage):
    pass


class AccurateFrozenVision(RepairedFrozenVision):
    block=SFPUAttentionVision.block


AccurateFrozenLanguage=SFPUAttentionLanguage
