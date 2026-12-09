"""Frozen TTNN conditioner for the layers whose KV tensors feed the FM expert."""
import ttml
import ttnn
import torch

from tenstorrent.ttml_qwen_conditioner import TTMLQwenConditioner
from tenstorrent.ttml_qwen_language import TTMLQwenLanguage, TextRoPE
from tenstorrent.ttml_qwen_vision import TTMLQwenVision, VisionHeads


class FMProjections:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.compute_config = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=False)

    def linear(self, x, prefix):
        native = ttml.autograd.PreferredPrecision.NATIVE
        weight = self.parameters[prefix + '.weight'].get_value(native)
        bias_name = prefix + '.bias'
        bias = self.parameters[bias_name].get_value(native) if bias_name in self.parameters else None
        # The published Qwen weights are BF16. Keep the residual of rounding
        # each FP32 activation so it also contributes to the matrix product.
        x = x.get_value(native)
        high = ttnn.typecast(x, ttnn.bfloat16)
        low = ttnn.typecast(ttnn.subtract(x, ttnn.typecast(high, ttnn.float32)), ttnn.bfloat16)
        weight = ttnn.typecast(weight, ttnn.bfloat16)
        options = dict(transpose_b=True, dtype=ttnn.float32, compute_kernel_config=self.compute_config,
                       core_grid=ttnn.CoreGrid(x=8, y=8))
        result = ttnn.add(ttnn.matmul(low, weight, **options), ttnn.matmul(high, weight, **options))
        if bias is not None:
            result = ttnn.add(result, ttnn.typecast(bias, ttnn.float32))
        return ttml.autograd.create_tensor(result, False)


class FMVision(FMProjections, TTMLQwenVision):
    pass


class FMCacheLanguage(FMProjections, TTMLQwenLanguage):
    def forward(self, x, rotations, mask, return_cache=False):
        assert return_cache
        assert ttml.autograd.AutoContext.get_instance().get_gradient_mode() == ttml.autograd.GradMode.DISABLED
        cache = []
        for layer in range(self.last_layer):
            x, pair = self.block(x, None, layer, rotations, mask)
            cache.append(pair)
        # The last selected layer contributes its rotated K and unrotated V.
        # Its attention output has no consumer in flow-matching inference.
        prefix = f'model.layers.{self.last_layer}'
        norm = self.norm(x, prefix + '.input_layernorm')
        heads = self.config.text_config.num_key_value_heads
        key = VisionHeads.apply(self.linear(norm, prefix + '.self_attn.k_proj'), heads)
        value = VisionHeads.apply(self.linear(norm, prefix + '.self_attn.v_proj'), heads)
        cache.append((TextRoPE.apply(key, *rotations), value))
        return None, cache


class FrozenFMConditioner(TTMLQwenConditioner):
    vision_type = FMVision
    language_type = FMCacheLanguage
    pixel_dtype = torch.float32

    def __init__(self, config, weights, selected_layers):
        last = max(selected_layers)
        assert min(selected_layers) >= 0 and last < config.text_config.num_hidden_layers
        used = {}
        for name, weight in weights.items():
            if name.startswith('visual.') or name == 'model.embed_tokens.weight':
                used[name] = weight
            elif name.startswith('model.layers.'):
                _, _, layer, suffix = name.split('.', 3)
                if int(layer) < last or (int(layer) == last and suffix.startswith(
                        ('input_layernorm.', 'self_attn.k_proj.', 'self_attn.v_proj.'))):
                    used[name] = weight
        super().__init__(config, used, vision_dtype=ttnn.float32, language_compute_dtype=ttnn.float32)
        self.language.last_layer = last
