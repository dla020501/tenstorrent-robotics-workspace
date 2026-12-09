"""CPU-only isolation of the official BF16 attention rounding contract."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import json
import math
from pathlib import Path

import torch
from transformers import Qwen2_5_VLForConditionalGeneration


class FlashProbe:
    def __init__(self, original):
        self.original, self.rows = original, []

    def __call__(self,q,k,v,attn_mask=None,dropout_p=0.,is_causal=False,scale=None,enable_gqa=False):
        if q.shape[-1] != 128:
            return self.original(q,k,v,attn_mask,dropout_p,is_causal,scale=scale,enable_gqa=enable_gqa)
        assert q.dtype == k.dtype == v.dtype == torch.bfloat16 and dropout_p == 0
        expected = self.original(q,k,v,attn_mask,dropout_p,is_causal,scale=scale,enable_gqa=enable_gqa)
        if q.shape[-3] != k.shape[-3]:
            k = k.repeat_interleave(q.shape[-3]//k.shape[-3],dim=-3)
            v = v.repeat_interleave(q.shape[-3]//v.shape[-3],dim=-3)
        scores = (q.float() @ k.float().transpose(-1,-2)) * (scale if scale is not None else q.shape[-1]**-0.5)
        if is_causal:
            scores = scores.masked_fill(~torch.ones(scores.shape[-2:],dtype=torch.bool).tril(),-math.inf)
        if attn_mask is not None:
            scores = scores.masked_fill(~attn_mask,-math.inf) if attn_mask.dtype == torch.bool else scores + attn_mask
        assert scores.shape[-1] <= 512
        maximum = scores.amax(-1,keepdim=True)
        maximum = torch.where(torch.isfinite(maximum),maximum,0)
        exponential = torch.exp(scores-maximum)
        denominator = exponential.sum(-1,keepdim=True).clamp_min(1e-30)
        output = ((exponential.bfloat16().float() @ v.float())/denominator).bfloat16()
        a,b = output.double(),expected.double()
        self.rows.append({'layer':len(self.rows),'same_input_NRMSE':float((a-b).norm()/b.norm()),
                          'same_input_max_abs':float((a-b).abs().max()),
                          'same_input_exact_fraction':float((a==b).float().mean())})
        return output


def main():
    torch.set_num_threads(16)
    root = Path('/data/s2/minseok/rdt2-assets/evidence/qwen_groot_repair_20261117')
    assert not (root/'CPU_flash_contract_probe.json').exists()
    data = torch.load(root/'trimmed_default.pt',weights_only=True,mmap=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        '/data/s2/minseok/rdt2-assets/rdt2_vq',local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation='sdpa').to(dtype=torch.bfloat16).eval().requires_grad_(False)
    model.model.layers = torch.nn.ModuleList(model.model.layers[:14])
    model.lm_head = torch.nn.Identity()
    probe = FlashProbe(torch.nn.functional.scaled_dot_product_attention)
    torch.nn.functional.scaled_dot_product_attention = probe
    with torch.inference_mode():
        output = model(**data['raw'],use_cache=True)
    torch.nn.functional.scaled_dot_product_attention = probe.original
    rows, cache = [], []
    for layer in range(14):
        pair = tuple(t.detach().clone() for t in output.past_key_values[layer])
        cache.append(pair)
        for kind,value,expected in zip(['K','V'],pair,data['cache'][layer]):
            a,b = value.double(),expected.double()
            rows.append({'layer':layer,'kind':kind,'NRMSE':float((a-b).norm()/b.norm()),'max_abs':float((a-b).abs().max())})
    report = {'completed':True,'scope':'CPU formula intervention; no NPU execution, vision unchanged',
              'contract':'BF16 unnormalized exponential times V, FP32 denominator, BF16 output; no normalized-probability rounding',
              'same_input_attention':probe.rows,'propagated_cache':rows,
              'max_KV_NRMSE':max(row['NRMSE'] for row in rows),
              'source':'https://github.com/pytorch/pytorch/blob/v2.7.1/aten/src/ATen/native/cpu/FlashAttentionKernel.cpp'}
    torch.save(cache,root/'CPU_flash_formula_cache.pt')
    (root/'CPU_flash_contract_probe.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
