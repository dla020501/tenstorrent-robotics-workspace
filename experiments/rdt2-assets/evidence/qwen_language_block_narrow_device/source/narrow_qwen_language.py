"""Experimental decoder backend using exact BF16 high-component bit splits."""
import ttnn
from tenstorrent.split_qwen_language import SplitLinear
from tenstorrent.split_narrow_product import matmul
from tenstorrent.ttml_qwen_language import TTMLQwenLanguage


class NarrowQwenLanguage(TTMLQwenLanguage):
    def linear(self,x,prefix):
        assert self.compute_dtype==ttnn.float32 and self.adapters is None
        if prefix=='lm_head':return super().linear(x,prefix)
        bias=self.parameters[prefix+'.bias'] if prefix+'.bias' in self.parameters else None
        return SplitLinear.apply(x,self.parameters[prefix+'.weight'],bias,self.fp32_programs,matmul)
