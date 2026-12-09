"""CPU-only published RDT2-FM evaluation on new official UR5e example shards.

This measures Appendix C.3 action errors, not Appendix D real-robot success.
The released checkpoint contract (24x20, zero state20) differs from D.3 (32,14).
"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from accelerate import Accelerator
from torch.nn.attention import SDPBackend, sdpa_kernel

from experiments.rdt2_sim.evaluate_cpu_policy import OriginalCPUPolicy
from models.rdt_runner import RDTRunner
from rdt.dataset import collate_fn
from rdt.sample import compute_action_errors
from tenstorrent.shard_data import RobotShardStream


def main():
    torch.set_num_threads(4)
    assets=Path('/data/s2/minseok/rdt2-assets')
    root=assets/'evidence/paper_cpu_20261108'
    assert not (root/'rdt2_cpu_registration.json').exists(), 'Preserve the registered experiment'
    dataset=RobotShardStream(sorted((root/'data').glob('*.tar')),assets/'bimanual_ur5e/instructions.json')
    groups={}
    for index,(path,key,parts) in enumerate(dataset.samples):
        with path.open('rb') as stream:
            offset,size=parts['meta.json'];stream.seek(offset)
            meta=json.loads(stream.read(size))
        groups.setdefault(path,{}).setdefault(meta['sub_task_instruction_key'],[]).append(index)
    original=RobotShardStream([assets/'bimanual_ur5e/shards/shard-31-000001.tar'],assets/'bimanual_ur5e/instructions.json')
    old_episodes={original[i]['meta']['sub_task_instruction_key'] for i in range(len(original))}
    cases=[]
    for path,episodes in sorted(groups.items()):
        chosen=sorted(episodes,key=lambda episode:hashlib.sha256(episode.encode()).hexdigest())[:8]
        assert len(chosen)==8
        for episode in chosen:
            indices=episodes[episode];index=indices[len(indices)//2];sample=dataset[index]
            assert episode not in old_episodes
            cases.append({'index':index,'key':sample['key'],'episode':episode,'shard':str(path),
                'instruction':dataset.instructions[episode],'image_pixel_sha256':hashlib.sha256(sample['image'].tobytes()).hexdigest()})
    assert len(cases)==32 and len({row['episode'] for row in cases})==32
    registration={'registered_utc':datetime.now(timezone.utc).isoformat(),'model':'RDT2-FM original published pretrained weights',
        'dataset':dataset.manifest,'samples':cases,'sample_selection':'8 episodes per shard ranked by SHA256 episode ID; middle frame of each; fixed before model predictions',
        'noise_seeds':[202611081,202611082,202611083],'inference_steps':5,'integration':'original Euler',
        'variants':['paper_bf16_expert','previous_fp32_expert'],'conditioner_dtype':'BF16',
        'task_success_measured':False,'closed_loop_rollouts':0,'training_updates':0,
        'differences_from_paper':['CPU SDPA instead of CUDA FlashAttention','Public checkpoint horizon24/state20 instead of Appendix D.3 horizon32/state14',
            'Official UR5e example recorded frames, not the unreleased4U real-robot trial suite','Metrics computed in FP32 using official rdt.sample.compute_action_errors',
            'Known disjoint from our previous downloaded training shard; pretraining membership unknown']}
    (root/'rdt2_cpu_registration.json').write_text(json.dumps(registration,indent=2)+'\n')
    paths=[Path(__file__),Path('rdt/dataset.py'),Path('rdt/sample.py'),Path('data/umi/pose_util.py'),
        Path('experiments/rdt2_sim/evaluate_cpu_policy.py'),Path('models/rdt_runner.py'),*Path('models/rdt').glob('*.py')]
    sources={str(path):hashlib.file_digest(path.open('rb'),'sha256').hexdigest() for path in paths}
    report={'completed':False,'scope':__doc__,'cpu_process_npu_access_denied':True,'npu_executions':0,'cuda_executions':0,
        'torch_version':torch.__version__,'source_sha256':sources,'records':[],'stage':'loading published CPU model'}
    output=root/'rdt2_cpu_results.json';output.write_text(json.dumps(report,indent=2)+'\n')
    accelerator=Accelerator(cpu=True)
    policy=OriginalCPUPolicy('pretrained')
    config=policy.config
    bf16=RDTRunner(config['action_dim'],config['pred_horizon'],
        {key:config[key] for key in ['rdt','act_adaptor','state_adaptor','noise_scheduler']},
        config['act_pos_emb_config'],state_dim=config['state_dim'],dtype=torch.bfloat16)
    bf16.load_state_dict(policy.expert.state_dict(),strict=True)
    bf16=bf16.to(torch.bfloat16).eval().requires_grad_(False)
    assert bf16.model.t_embedder.dtype==torch.bfloat16
    weights_path=Path(Path('outputs/tenstorrent/checkpoint/weights_path.txt').read_text().strip())
    report['original_fm_weights_sha256']=hashlib.file_digest(weights_path.open('rb'),'sha256').hexdigest()
    assert policy.expert.num_inference_timesteps==bf16.num_inference_timesteps==5
    evidence=[]
    for case in cases:
        sample=dataset[case['index']]
        batch=collate_fn([sample],policy.processor,dataset.instructions,image_corruption=False,state_dim=20)
        raw=dict(batch['vision_language_model_inputs']);begin=time.monotonic()
        with torch.inference_mode():result=policy.qwen(**raw,use_cache=True,logits_to_keep=1)
        cache=[(layer.keys,layer.values) for layer in result.past_key_values.layers]
        cache=[cache[i] for i in policy.config['selected_layers']]
        feature_seconds=time.monotonic()-begin
        gt=batch['actions'].float();baseline=policy.normalizer['action'].unnormalize(torch.zeros_like(gt))
        baseline_errors=compute_action_errors(accelerator,baseline,gt,2)
        for seed in registration['noise_seeds']:
            noise=torch.randn(gt.shape,generator=torch.Generator().manual_seed(seed+int(case['key'])))
            predictions={}
            for label,expert,dtype in [('paper_bf16_expert',bf16,torch.bfloat16),('previous_fp32_expert',policy.expert,torch.float32)]:
                begin=time.monotonic()
                with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
                    normalized=expert.predict_action(lang_kv_cache=[tuple(v.to(dtype) for v in pair) for pair in cache],
                        lang_attn_mask=raw['attention_mask'].bool(),state_tokens=batch['states'].to(dtype),noisy_action=noise.to(dtype))
                    prediction=policy.normalizer['action'].unnormalize(normalized.float())
                seconds=time.monotonic()-begin;assert torch.isfinite(prediction).all()
                metrics=compute_action_errors(accelerator,prediction,gt,2)
                assert all(np.isfinite(v) for v in metrics.values())
                record={'key':case['key'],'episode':case['episode'],'seed':seed,'variant':label,'feature_seconds':feature_seconds,
                    'expert_seconds':seconds,**metrics,'zero_normalized_baseline_errors':baseline_errors}
                report['records'].append(record);predictions[label]=prediction
                print(json.dumps(record),flush=True)
            evidence.append({'key':case['key'],'seed':seed,'noise':noise,'target_actions':gt,'predictions':predictions})
        report['stage']=f'completed{len(report["records"])//6}/32 frames'
        output.write_text(json.dumps(report,indent=2)+'\n')
    report['summary']={}
    for variant in registration['variants']:
        rows=[row for row in report['records'] if row['variant']==variant]
        metrics={key:sum(row[key] for row in rows)/len(rows) for key in ['action_mse_error','action_mse_error_pos','action_geodesic_error_rot','action_mse_error_width']}
        metrics.update(position_rmse_m=metrics['action_mse_error_pos']**.5,gripper_width_rmse_m=metrics['action_mse_error_width']**.5,
            samples=32,independent_episodes=32,noise_draws_per_frame=3,predictions=len(rows),
            mean_feature_seconds=sum(row['feature_seconds'] for row in rows)/len(rows),mean_expert_seconds=sum(row['expert_seconds'] for row in rows)/len(rows))
        report['summary'][variant]=metrics
    assert all(hashlib.file_digest(Path(path).open('rb'),'sha256').hexdigest()==digest for path,digest in sources.items())
    target=root/'rdt2_cpu_predictions.pt';torch.save(evidence,target)
    report.update(completed=True,stage='CPU paper-metric evaluation complete; no robot-task success measured',
        evidence_sha256=hashlib.file_digest(target.open('rb'),'sha256').hexdigest(),all_declared_sources_unchanged=True,
        finished_utc=datetime.now(timezone.utc).isoformat())
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report['summary'],indent=2),flush=True)


if __name__=='__main__':main()
