"""Repeat the same registered RDT2 frames with official repository software versions.

Torch2.7.1 CPU and Transformers4.51.3, published BF16 weights, Euler5steps.
This remains an offline Appendix C.3 metric evaluation, not robot task success.
"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
import time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
import transformers
from accelerate import Accelerator
from torch.nn.attention import SDPBackend,sdpa_kernel
from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
from models.normalizer import LinearNormalizer
from models.rdt_runner import RDTRunner
from rdt.dataset import collate_fn
from rdt.sample import compute_action_errors
from tenstorrent.shard_data import RobotShardStream


def main():
    assert torch.__version__=='2.7.1+cpu' and transformers.__version__=='4.51.3'
    torch.set_num_threads(4)
    assets=Path('/data/s2/minseok/rdt2-assets');root=assets/'evidence/paper_cpu_20261108'
    output=root/'rdt2_official_versions.json';assert not output.exists()
    registration=json.loads((root/'rdt2_cpu_registration.json').read_text())
    data=RobotShardStream(sorted((root/'data').glob('*.tar')),assets/'bimanual_ur5e/instructions.json')
    assert data.manifest==registration['dataset']
    config=json.loads((root/'official_fm_config.json').read_text())
    assert config==json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    processor=AutoProcessor.from_pretrained(assets/'qwen_processor',padding_side='left',use_fast=True,local_files_only=True)
    qwen=Qwen2_5_VLForConditionalGeneration.from_pretrained(assets/'rdt2_vq',local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().requires_grad_(False)
    expert=RDTRunner(config['action_dim'],config['pred_horizon'],
        {k:config[k] for k in ['rdt','act_adaptor','state_adaptor','noise_scheduler']},config['act_pos_emb_config'],
        state_dim=config['state_dim'],dtype=torch.bfloat16)
    weights_path=Path(Path('outputs/tenstorrent/checkpoint/weights_path.txt').read_text().strip())
    expert.load_state_dict(torch.load(weights_path,map_location='cpu',weights_only=True,mmap=True),strict=True)
    expert=expert.to(torch.bfloat16).eval().requires_grad_(False)
    with torch.serialization.safe_globals([torch.nn.ParameterDict]):
        params=torch.load(assets/'rvq/umi_normalizer_wo_downsample_indentity_rot.pt',map_location='cpu',weights_only=True)
    normalizer=LinearNormalizer();normalizer.params_dict=params;normalizer.requires_grad_(False)
    accelerator=Accelerator(cpu=True)
    paths=[Path(__file__),Path('rdt/dataset.py'),Path('rdt/sample.py'),Path('data/umi/pose_util.py'),
        Path('models/rdt_runner.py'),*Path('models/rdt').glob('*.py')]
    hashes={str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths}
    report={'completed':False,'scope':__doc__,'cpu_process_npu_access_denied':True,'npu_executions':0,'cuda_available':torch.cuda.is_available(),
        'torch_version':torch.__version__,'transformers_version':transformers.__version__,'source_sha256':hashes,'records':[],
        'registration_sha256':hashlib.file_digest((root/'rdt2_cpu_registration.json').open('rb'),'sha256').hexdigest(),
        'weights_sha256':hashlib.file_digest(weights_path.open('rb'),'sha256').hexdigest(),'stage':'same registered frames, official software versions'}
    assert not report['cuda_available'];evidence=[]
    for case in registration['samples']:
        sample=data[case['index']];assert sample['key']==case['key']
        batch=collate_fn([sample],processor,data.instructions,image_corruption=False,state_dim=20)
        raw=dict(batch['vision_language_model_inputs']);begin=time.monotonic()
        with torch.inference_mode():result=qwen(**raw,use_cache=True)
        cache=[result.past_key_values[i] for i in config['selected_layers']]
        feature_seconds=time.monotonic()-begin;target=batch['actions'].float()
        for seed in registration['noise_seeds']:
            noise=torch.randn(target.shape,generator=torch.Generator().manual_seed(seed+int(case['key'])))
            begin=time.monotonic()
            with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
                normalized=expert.predict_action(lang_kv_cache=cache,lang_attn_mask=raw['attention_mask'].bool(),
                    state_tokens=batch['states'].to(torch.bfloat16),noisy_action=noise.to(torch.bfloat16))
                prediction=normalizer['action'].unnormalize(normalized.float())
            seconds=time.monotonic()-begin;assert torch.isfinite(prediction).all()
            errors=compute_action_errors(accelerator,prediction,target,2);assert all(np.isfinite(v) for v in errors.values())
            row={'key':case['key'],'episode':case['episode'],'seed':seed,'feature_seconds':feature_seconds,'expert_seconds':seconds,**errors}
            report['records'].append(row);evidence.append({'key':case['key'],'seed':seed,'prediction':prediction,'target':target,'raw_token_ids':raw['input_ids'],'raw_image_grid':raw['image_grid_thw']})
            print(json.dumps(row),flush=True)
        report['stage']=f'official versions:completed{len(report["records"])//3}/32 frames'
        output.write_text(json.dumps(report,indent=2)+'\n')
    rows=report['records'];metrics={key:sum(row[key] for row in rows)/len(rows) for key in ['action_mse_error','action_mse_error_pos','action_geodesic_error_rot','action_mse_error_width']}
    metrics.update(position_rmse_m=metrics['action_mse_error_pos']**.5,gripper_width_rmse_m=metrics['action_mse_error_width']**.5,
        samples=32,noise_draws_per_frame=3,predictions=96)
    target=root/'rdt2_official_versions_predictions.pt';torch.save(evidence,target)
    assert all(hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()==digest for p,digest in hashes.items())
    report.update(completed=True,summary=metrics,all_declared_sources_unchanged=True,finished_utc=datetime.now(timezone.utc).isoformat(),
        evidence_sha256=hashlib.file_digest(target.open('rb'),'sha256').hexdigest(),stage='official CPU software-version evaluation complete; no robot-task success measured')
    output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(metrics,indent=2),flush=True)


if __name__=='__main__':main()
