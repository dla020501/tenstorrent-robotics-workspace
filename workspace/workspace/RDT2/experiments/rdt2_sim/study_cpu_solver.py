"""CPU-only5/10/20 Euler-step study at the300-step checkpoint.

Uses the same NPU-generated frozen KV inputs and shared CPU noise per case.
This is an offline expert study, not an independent full-policy native gate.
"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
import time
from pathlib import Path
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from models.rdt_runner import RDTRunner
from models.normalizer.normalizer import LinearNormalizer
from data.umi.pose_util import rot6d_to_mat_torch


def main():
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/three_hour_20261108')
    training=json.loads((root/'sim_training.json').read_text());assert training['completed']
    config=json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    weights=torch.load(training['trained_weights']['path'],weights_only=True,mmap=True,map_location='cpu')
    expert=RDTRunner(config['action_dim'],config['pred_horizon'],{k:config[k] for k in ['rdt','act_adaptor','state_adaptor','noise_scheduler']},config['act_pos_emb_config'],state_dim=config['state_dim'],dtype=torch.float32)
    expert.load_state_dict(weights,strict=True,assign=True);expert.eval().requires_grad_(False)
    with torch.serialization.safe_globals([torch.nn.ParameterDict]):params=torch.load(root.parent.parent/'rvq/umi_normalizer_wo_downsample_indentity_rot.pt',weights_only=True,map_location='cpu')
    normalizer=LinearNormalizer();normalizer.params_dict=params;normalizer.requires_grad_(False)
    report={'completed':False,'scope':__doc__,'npu_executions':0,'checkpoint':training['trained_weights'],'cases':[],'summary':{}}
    path=root/'cpu_solver_study.json'
    for index,case in enumerate(training['heldout_before']):
        cache=torch.load(root/'sim_native_conditioner_cache'/(case['key']+'.pt'),weights_only=True,map_location='cpu')
        noise=torch.randn((1,24,20),generator=torch.Generator().manual_seed(20261108+200000+index))
        for steps in [5,10,20]:
            expert.num_inference_timesteps=steps;begin=time.monotonic()
            with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
                normalized=expert.predict_action(lang_kv_cache=cache['kv'],lang_attn_mask=cache['mask'][0,0,0,:].reshape(1,-1).bool(),state_tokens=torch.zeros(1,1,20),noisy_action=noise.clone())
                physical=normalizer['action'].unnormalize(normalized).reshape(24,20)
            seconds=time.monotonic()-begin;assert torch.isfinite(physical).all();truth=cache['action'];rotations=[]
            for start in [3,13]:
                actual=rot6d_to_mat_torch(physical[:,start:start+6]);expected=rot6d_to_mat_torch(truth[:,start:start+6])
                relative=actual@expected.transpose(-1,-2)
                rotations.append(torch.acos(((relative.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2).clamp(-1,1))*180/torch.pi)
            report['cases'].append({'key':case['key'],'steps':steps,'seconds':seconds,
                'position_rmse_m':float((physical[:,[0,1,2,10,11,12]]-truth[:,[0,1,2,10,11,12]]).square().mean().sqrt()),
                'rotation_mean_deg':float(torch.cat(rotations).mean()),'gripper_mae_m':float((physical[:,[9,19]]-truth[:,[9,19]]).abs().mean())})
        path.write_text(json.dumps(report,indent=2)+'\n')
    for steps in [5,10,20]:
        rows=[row for row in report['cases'] if row['steps']==steps]
        report['summary'][steps]={name:sum(row[name] for row in rows)/len(rows) for name in ['seconds','position_rmse_m','rotation_mean_deg','gripper_mae_m']}
    report['completed']=True;report['source_sha256']={str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in [Path(__file__),Path('models/rdt_runner.py'),*Path('models/rdt').glob('*.py')]}
    path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report['summary'],indent=2),flush=True)


if __name__=='__main__':main()
