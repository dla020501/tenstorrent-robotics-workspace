"""Experimental Qwen decoder with single-program prepared-operand products."""
import ttnn
from tenstorrent.staged_bilateral_matmul import matmul
from tenstorrent.bilateral_qwen_language import FusedBilateralLinear
from tenstorrent.ttml_qwen_language import TTMLQwenLanguage


class StagedBilateralQwenLanguage(TTMLQwenLanguage):
    def linear(self,x,prefix):
        assert self.compute_dtype==ttnn.float32 and self.adapters is None
        if prefix=='lm_head':return super().linear(x,prefix)
        bias=self.parameters[prefix+'.bias'] if prefix+'.bias' in self.parameters else None
        return FusedBilateralLinear.apply(x,self.parameters[prefix+'.weight'],bias,self.fp32_programs,matmul)
