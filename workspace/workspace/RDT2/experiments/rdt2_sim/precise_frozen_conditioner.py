"""Frozen-only Qwen projection repair using compensated native matrix products.

Preserves BF16 layer boundaries, adds bias in FP32 before the final cast, and
does not change weights, architecture, masks, or provide training adjoints.
"""
import ttnn
import ttml
from experiments.rdt2_sim.frozen_attention import MatrixCoreAttentionVision, MatrixCoreAttentionLanguage
from tenstorrent.split_high_product import high_product


def project(model,x,prefix):
    assert ttml.autograd.AutoContext.get_instance().get_gradient_mode()==ttml.autograd.GradMode.DISABLED
    assert all(not p.get_requires_grad() for p in model.parameters.values())
    value=x.get_value(ttml.autograd.PreferredPrecision.NATIVE)
    weight=model.parameters[prefix+'.weight'].get_value(ttml.autograd.PreferredPrecision.NATIVE)
    assert value.dtype==weight.dtype==ttnn.bfloat16
    config=ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,fp32_dest_acc_en=True,packer_l1_acc=False)
    output=high_product(value,ttnn.transpose(weight,-1,-2),config)
    if prefix+'.bias' in model.parameters:
        bias=model.parameters[prefix+'.bias'].get_value(ttml.autograd.PreferredPrecision.NATIVE)
        output=ttnn.add(output,ttnn.typecast(bias,ttnn.float32))
    return ttml.autograd.create_tensor(ttnn.typecast(output,ttnn.bfloat16),False)


class PreciseFrozenVision(MatrixCoreAttentionVision):
    def linear(self,x,prefix):
        return project(self,x,prefix)


class PreciseFrozenLanguage(MatrixCoreAttentionLanguage):
    def linear(self,x,prefix):
        return project(self,x,prefix)


class SFPUFrozenVision(MatrixCoreAttentionVision):
    def linear(self,x,prefix):
        from tenstorrent.sfpu_linear import linear
        assert ttml.autograd.AutoContext.get_instance().get_gradient_mode()==ttml.autograd.GradMode.DISABLED
        bias=self.parameters[prefix+'.bias'].get_value(ttml.autograd.PreferredPrecision.NATIVE) if prefix+'.bias' in self.parameters else None
        return ttml.autograd.create_tensor(linear(x.get_value(ttml.autograd.PreferredPrecision.NATIVE),
            self.parameters[prefix+'.weight'].get_value(ttml.autograd.PreferredPrecision.NATIVE),bias),False)


class SFPUFrozenLanguage(MatrixCoreAttentionLanguage):
    def linear(self,x,prefix):
        from tenstorrent.sfpu_linear import linear
        assert ttml.autograd.AutoContext.get_instance().get_gradient_mode()==ttml.autograd.GradMode.DISABLED
        bias=self.parameters[prefix+'.bias'].get_value(ttml.autograd.PreferredPrecision.NATIVE) if prefix+'.bias' in self.parameters else None
        return ttml.autograd.create_tensor(linear(x.get_value(ttml.autograd.PreferredPrecision.NATIVE),
            self.parameters[prefix+'.weight'].get_value(ttml.autograd.PreferredPrecision.NATIVE),bias),False)
