"""Original FP32 FM inference using independently recorded BF16 Qwen caches.

Real image/instruction, explicit seeded noise and zero/nonzero synthetic state.
No native intermediate enters this CPU oracle; no robot-task claim is made.
"""
import hashlib
import json
from pathlib import Path
from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from models.rdt_runner import RDTRunner
from models.normalizer.normalizer import LinearNormalizer


def main():
    torch.set_num_threads(4);torch.manual_seed(20261105)
    assets=Path('/data/s2/minseok/rdt2-assets');root=assets/'evidence/fm_policy_reference';root.mkdir(exist_ok=True)
    reference=assets/'evidence/qwen_language_reference'
    qwen_report=json.loads((reference/'result.json').read_text());assert qwen_report['passed']
    with (reference/'evidence.pt').open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==qwen_report['evidence_sha256']
    qwen=torch.load(reference/'evidence.pt',weights_only=True,mmap=True)
    checkpoint=Path('outputs/tenstorrent/checkpoint');config=json.loads((checkpoint/'source.json').read_text())['config']
    weights_path=Path((checkpoint/'weights_path.txt').read_text().strip())
    weights=torch.load(weights_path,weights_only=True,mmap=True,map_location='cpu')
    model=RDTRunner(config['action_dim'],config['pred_horizon'],
        {k:config[k] for k in ['rdt','act_adaptor','state_adaptor','noise_scheduler']},
        config['act_pos_emb_config'],state_dim=config['state_dim'],dtype=torch.float32)
    model.load_state_dict({name:value.float() for name,value in weights.items()},strict=True,assign=True)
    model.eval().requires_grad_(False)
    path=assets/'rvq/umi_normalizer_wo_downsample_indentity_rot.pt'
    with torch.serialization.safe_globals([torch.nn.ParameterDict]):parameters=torch.load(path,weights_only=True,map_location='cpu')
    normalizer=LinearNormalizer();normalizer.params_dict=parameters;normalizer.requires_grad_(False)
    cache=[tuple(value.float() for value in qwen['cache'][layer]) for layer in config['selected_layers']]
    noise=torch.randn(1,24,20);cases=[]
    for name,state in [('zero_state',torch.zeros(1,1,20)),('nonzero_synthetic_state',torch.linspace(-0.25,0.25,20).reshape(1,1,20))]:
        with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
            normalized=model.predict_action(lang_kv_cache=cache,lang_attn_mask=qwen['raw_inputs']['attention_mask'].bool(),
                state_tokens=state,noisy_action=noise)
            actions=normalizer['action'].unnormalize(normalized)
        assert torch.isfinite(normalized).all() and torch.isfinite(actions).all()
        cases.append({'name':name,'state':state,'noise':noise,'normalized':normalized,'actions':actions})
    assert not torch.equal(cases[0]['normalized'],cases[1]['normalized'])
    torch.save({'sample_key':qwen['sample_key'],'cases':cases},root/'evidence.pt')
    paths=[Path(__file__),weights_path,path,checkpoint/'source.json',reference/'result.json',
        Path('models/rdt_runner.py'),*sorted(Path('models/rdt').glob('*.py')),*sorted(Path('models/normalizer').glob('*.py'))]
    report={'passed':True,'scope':__doc__,'npu_executions':0,'sample_key':qwen['sample_key'],
        'expert_dtype':'float32','conditioner_dtype':'bfloat16','attention':'SDPBackend.MATH',
        'original_qwen_evidence_sha256':qwen_report['evidence_sha256'],'cases':[c['name'] for c in cases],
        'selected_layers':config['selected_layers'],'inference_steps':config['noise_scheduler']['num_inference_timesteps'],
        'measured_proprioception_claimed':False,'robot_task_quality_qualified':False,'source_sha256':{}}
    for p in paths:
        with p.open('rb') as stream:report['source_sha256'][str(p)]=hashlib.file_digest(stream,'sha256').hexdigest()
    (root/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
