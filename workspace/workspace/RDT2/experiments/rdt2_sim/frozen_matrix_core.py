"""Candidate BF16 matrix-core projections for the frozen FM conditioner only.

No training adjoints are provided or changed. Qualify full policy numerics and
timing against the original CPU and current native path before promotion.
"""
import ttnn
import ttml
from tenstorrent.ttml_qwen_language import TTMLQwenLanguage
from tenstorrent.ttml_qwen_vision import TTMLQwenVision


def project(model,x,prefix):
    value=x.get_value(ttml.autograd.PreferredPrecision.NATIVE)
    weight=model.parameters[prefix+'.weight'].get_value(ttml.autograd.PreferredPrecision.NATIVE)
    bias=model.parameters[prefix+'.bias'].get_value(ttml.autograd.PreferredPrecision.NATIVE) if prefix+'.bias' in model.parameters else None
    assert value.dtype==weight.dtype==ttnn.bfloat16
    assert all(not p.get_requires_grad() for p in model.parameters.values())
    config=ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,fp32_dest_acc_en=True,packer_l1_acc=False)
    output=ttnn.linear(value,weight,bias=bias,transpose_b=True,dtype=ttnn.float32,
        compute_kernel_config=config,core_grid=ttnn.CoreGrid(x=8,y=8))
    return ttml.autograd.create_tensor(ttnn.typecast(output,ttnn.bfloat16),False)


class MatrixCoreFrozenVision(TTMLQwenVision):
    def linear(self,x,prefix):
        assert self.dtype==ttnn.bfloat16 and self.adapters is None
        return project(self,x,prefix)


class MatrixCoreFrozenLanguage(TTMLQwenLanguage):
    def linear(self,x,prefix):
        assert self.compute_dtype==ttnn.bfloat16 and self.adapters is None
        return project(self,x,prefix)
