"""CPU default-vs-Math Qwen conditioning on the known sensitive observation."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()
import json
from pathlib import Path
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
from transformers import Qwen2_5_VLForConditionalGeneration
from models.rdt_runner import RDTRunner


def main():
    torch.set_num_threads(16);assets=Path('/data/s2/minseok/rdt2-assets');root=assets/'evidence/qwen_repair_20261112'
    assert not (root/'cpu_math_backend.json').exists()
    fixture=torch.load(assets/'evidence/real_training_math_20261112/failure_cpu.pt',weights_only=True)
    qwen=Qwen2_5_VLForConditionalGeneration.from_pretrained(assets/'rdt2_vq',local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().requires_grad_(False)
    qwen.model.layers=torch.nn.ModuleList(qwen.model.layers[:14]);qwen.lm_head=torch.nn.Identity()
    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):features=qwen(**fixture['item']['raw_inputs'],use_cache=True)
    cache=[tuple(v.float() for v in features.past_key_values[i]) for i in range(14)]
    cfg=json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    expert=RDTRunner(cfg['action_dim'],cfg['pred_horizon'],{k:cfg[k] for k in ['rdt','act_adaptor','state_adaptor','noise_scheduler']},cfg['act_pos_emb_config'],state_dim=20,dtype=torch.float32).eval()
    expert.load_state_dict(torch.load(assets/'evidence/cpu_reactive_teacher_20261108/weights_step_000250.pt',weights_only=True,mmap=True))
    with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
        out=expert.predict_action(lang_kv_cache=cache,lang_attn_mask=fixture['item']['raw_inputs']['attention_mask'].bool(),state_tokens=torch.zeros(1,1,20),noisy_action=fixture['noise'].clone())
    ref=fixture['item']['cpu_normalized'];rows={}
    rows['cpu_math_Qwen_vs_cpu_default_Qwen']=float((out.double()-ref.double()).norm()/ref.double().norm())
    for variant in ['combined','gelu','sfpu_attention']:
        native=torch.load(assets/f'evidence/real_training_math_20261112/failure_native_{variant}_repair.pt',weights_only=True)['native_cache_action']
        rows[f'native_{variant}_vs_cpu_math_Qwen']=float((native.double()-out.double()).norm()/out.double().norm())
    torch.save(dict(cache=cache,normalized=out),root/'cpu_math_backend.pt')
    (root/'cpu_math_backend.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
