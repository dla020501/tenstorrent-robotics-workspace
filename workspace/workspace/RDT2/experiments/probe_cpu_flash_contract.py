"""CPU formula probe of the pinned CPU Flash BF16 exponential rounding contract.

Reference investigation only, no NPU execution and not a replacement deployed
policy. The equation follows PyTorch v2.7.1 FlashAttentionKernel.cpp.
"""
import math
import torch


def flash_formula(q,k,v,attn_mask=None,dropout_p=0.,is_causal=False,scale=None,enable_gqa=False):
    if q.dtype!=torch.bfloat16:
        return original_sdpa(q,k,v,attn_mask,dropout_p,is_causal,scale=scale,enable_gqa=enable_gqa)
    assert dropout_p==0.
    if q.shape[1]!=k.shape[1]:
        k=k.repeat_interleave(q.shape[1]//k.shape[1],1);v=v.repeat_interleave(q.shape[1]//v.shape[1],1)
    factor=1/math.sqrt(q.shape[-1]) if scale is None else scale
    maximum=torch.full((*q.shape[:-1],1),-float('inf'));denominator=torch.zeros_like(maximum)
    total=torch.zeros((*q.shape[:-1],v.shape[-1]))
    if is_causal:attn_mask=torch.ones(q.shape[-2],k.shape[-2],dtype=torch.bool).tril()
    for start in range(0,k.shape[-2],512):
        end=min(start+512,k.shape[-2]);scores=(q.float()@k[...,start:end,:].float().transpose(-1,-2))*factor
        if attn_mask is not None:
            mask=attn_mask[...,start:end]
            scores=scores.masked_fill(~mask,-float('inf')) if mask.dtype==torch.bool else scores+mask
        new_max=torch.maximum(maximum,scores.amax(-1,keepdim=True))
        correction=torch.exp(maximum-new_max).nan_to_num()
        exponential=torch.exp(scores-new_max).nan_to_num()
        total=total*correction+exponential.bfloat16().float()@v[...,start:end,:].float()
        denominator=denominator*correction+exponential.sum(-1,keepdim=True)
        maximum=new_max
    return (total/denominator.clamp_min(1e-30)).bfloat16()


def main():
    from tenstorrent.offline_devices import deny_npu_access
    deny_npu_access()
    import json
    from pathlib import Path
    from transformers import Qwen2_5_VLForConditionalGeneration
    from models.rdt_runner import RDTRunner
    from torch.nn.attention import SDPBackend,sdpa_kernel
    global original_sdpa
    torch.set_num_threads(16);assets=Path('/data/s2/minseok/rdt2-assets');root=assets/'evidence/qwen_repair_20261112'
    assert not (root/'cpu_flash_contract.json').exists()
    fixture=torch.load(assets/'evidence/real_training_math_20261112/failure_cpu.pt',weights_only=True)
    qwen=Qwen2_5_VLForConditionalGeneration.from_pretrained(assets/'rdt2_vq',local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().requires_grad_(False)
    qwen.model.layers=torch.nn.ModuleList(qwen.model.layers[:14]);qwen.lm_head=torch.nn.Identity()
    original_sdpa=torch.nn.functional.scaled_dot_product_attention;torch.nn.functional.scaled_dot_product_attention=flash_formula
    with torch.inference_mode():features=qwen(**fixture['item']['raw_inputs'],use_cache=True)
    torch.nn.functional.scaled_dot_product_attention=original_sdpa
    cache=[tuple(v.float() for v in features.past_key_values[i]) for i in range(14)]
    cfg=json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    expert=RDTRunner(cfg['action_dim'],cfg['pred_horizon'],{k:cfg[k] for k in ['rdt','act_adaptor','state_adaptor','noise_scheduler']},cfg['act_pos_emb_config'],state_dim=20,dtype=torch.float32).eval()
    expert.load_state_dict(torch.load(assets/'evidence/cpu_reactive_teacher_20261108/weights_step_000250.pt',weights_only=True,mmap=True))
    with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
        out=expert.predict_action(lang_kv_cache=cache,lang_attn_mask=fixture['item']['raw_inputs']['attention_mask'].bool(),state_tokens=torch.zeros(1,1,20),noisy_action=fixture['noise'].clone())
    expected=fixture['item']['cpu_normalized'];error=float((out.double()-expected.double()).norm()/expected.double().norm())
    report={'completed':True,'scope':__doc__,'relative_action_error_vs_original_CPU_default':error,
        'allclose':torch.allclose(out,expected,atol=.04,rtol=.04),'npu_executions':0,
        'source':'https://github.com/pytorch/pytorch/blob/v2.7.1/aten/src/ATen/native/cpu/FlashAttentionKernel.cpp'}
    torch.save(dict(cache=cache,normalized=out),root/'cpu_flash_contract.pt')
    (root/'cpu_flash_contract.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
