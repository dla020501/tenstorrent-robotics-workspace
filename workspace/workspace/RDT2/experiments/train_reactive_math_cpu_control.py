"""CPU250 control changing only FM SDPA Flash to Math, identical frozen features.

This complements, and never replaces, the original successful CPU250 comparator.
Qwen features, initialization, examples, RNG, BF16 autocast, batch16x2 and
optimizer settings remain identical. No NPU access or native learned fallback.
"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
import time
from pathlib import Path
import torch
from accelerate import Accelerator
from torch.nn.attention import SDPBackend,sdpa_kernel
from models.rdt_runner import RDTRunner
from models.normalizer import LinearNormalizer
from experiments.rdt2_reactive_cpu_training import validation


def main():
    assert torch.__version__=='2.7.1+cpu'
    torch.set_num_threads(16);torch.set_num_interop_threads(1)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/matched_reactive_training_20261116')
    prior=root.parent/'cpu_reactive_teacher_20261108'
    target=root/'cpu_math_training.json';assert not target.exists()
    data=torch.load(root/'cpu_first_step.pt',weights_only=True,mmap=True)
    inputs=torch.load(root/'historical_training_inputs.pt',weights_only=True,mmap=True)
    records=torch.load(prior/'corrected_cpu_features.pt',weights_only=True,mmap=True)
    cfg=data['config']
    model=RDTRunner(cfg['action_dim'],cfg['pred_horizon'],
        {key:cfg[key] for key in ['rdt','act_adaptor','state_adaptor','noise_scheduler']},
        cfg['act_pos_emb_config'],state_dim=cfg['state_dim'],dtype=torch.float32)
    model.load_state_dict(torch.load(data['initial_weights'],weights_only=True,mmap=True,map_location='cpu'),strict=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-7,betas=(.9,.999),eps=1e-8,weight_decay=.01)
    torch.set_rng_state(inputs['rng_start'])
    with torch.random.fork_rng(devices=[]):
        for _ in range(250):
            for _ in range(2):
                torch.randn((16,24,20));model.sample_timesteps(16,torch.device('cpu'))
        expected_rng250=torch.get_rng_state()
    report={'scope':__doc__,'completed':False,'stage':'CPU Math expert training','updates':[],
        'source_sha256':hashlib.file_digest(Path(__file__).open('rb'),'sha256').hexdigest(),
        'same_historical_noise_indices_hyperparameters':True,'planned_updates':250,'actual_optimizer_updates':0,
        'cpu_process_npu_access_denied':True}
    target.write_text(json.dumps(report,indent=2)+'\n')
    with sdpa_kernel(SDPBackend.MATH):
        for step in range(250):
            begin=time.monotonic();optimizer.zero_grad(set_to_none=True);losses=[]
            for group in optimizer.param_groups:group['lr']=3e-5*min((step+1)/100,1.)
            for start in [0,16]:
                rows=[records['train'][int(i)] for i in inputs['indices'][step,start:start+16]]
                batch={'lang_kv_cache':[tuple(torch.cat([r['cache'][layer][part] for r in rows]) for part in range(2)) for layer in range(14)],
                    'lang_attn_mask':torch.cat([r['mask'] for r in rows]),'state_tokens':torch.cat([r['states'] for r in rows]),
                    'action_gt':torch.cat([r['normalized'] for r in rows])}
                with torch.autocast('cpu',dtype=torch.bfloat16):loss=model.compute_loss(**batch)
                (loss/2).backward();losses.append(float(loss.detach()))
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
            report['updates'].append({'step':step+1,'loss':sum(losses)/2,'gradient_norm':float(norm),
                'seconds':time.monotonic()-begin})
            report['actual_optimizer_updates']=step+1;target.write_text(json.dumps(report,indent=2)+'\n')
            print(json.dumps(report['updates'][-1]),flush=True)
        assert torch.equal(torch.get_rng_state(),expected_rng250)
        torch.save(model.state_dict(),root/'cpu_math_step000250_weights.pt')
        torch.save(torch.get_rng_state(),root/'cpu_math_rng250.pt')
        with torch.serialization.safe_globals([torch.nn.ParameterDict]):
            params=torch.load(root.parent.parent/'rvq/umi_normalizer_wo_downsample_indentity_rot.pt',weights_only=True,map_location='cpu')
        normalizer=LinearNormalizer();normalizer.params_dict=params;normalizer.requires_grad_(False)
        report['heldout_math_inference']=validation(model,records['heldout'],normalizer,Accelerator(cpu=True))
    report.update(completed=True,stage='CPU Math-only FM control trained250 updates; rollout separate')
    target.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
