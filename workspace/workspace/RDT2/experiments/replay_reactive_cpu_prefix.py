"""Replay the original successful CPU recipe, preserving matched checkpoints.

This audits recovery of the historical training sequence; it never replaces
the original CPU comparator with a newly selected or tuned policy.
"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
import time
from pathlib import Path
import torch
from models.rdt_runner import RDTRunner


def main():
    assert torch.__version__=='2.7.1+cpu'
    torch.set_num_threads(16);torch.set_num_interop_threads(1)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/matched_reactive_training_20261116')
    prior=root.parent/'cpu_reactive_teacher_20261108';target=root/'cpu_replay.json';assert not target.exists()
    registered=json.loads((prior/'registration.json').read_text())
    source_matches={name:hashlib.file_digest(Path(name).open('rb'),'sha256').hexdigest()==digest
        for name,digest in registered['source_sha256'].items()}
    assert all(source_matches.values()),source_matches
    inputs=torch.load(root/'historical_training_inputs.pt',weights_only=True,mmap=True)
    data=torch.load(root/'cpu_first_step.pt',weights_only=True,mmap=True)
    records=torch.load(prior/'corrected_cpu_features.pt',weights_only=True,mmap=True)['train']
    historical=json.loads((prior/'training.json').read_text())['updates']
    cfg=data['config'];model=RDTRunner(cfg['action_dim'],cfg['pred_horizon'],
        {key:cfg[key] for key in ['rdt','act_adaptor','state_adaptor','noise_scheduler']},
        cfg['act_pos_emb_config'],state_dim=cfg['state_dim'],dtype=torch.float32)
    model.load_state_dict(torch.load(data['initial_weights'],weights_only=True,mmap=True,map_location='cpu'),strict=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-7,betas=(.9,.999),eps=1e-8,weight_decay=.01)
    torch.set_rng_state(inputs['rng_start'])
    report={'scope':__doc__,'completed':False,'historical_source_hashes_match':source_matches,
        'cpu_process_npu_access_denied':True,'actual_optimizer_updates':0,'updates':[]}
    for step in range(250):
        begin=time.monotonic();optimizer.zero_grad(set_to_none=True);losses=[]
        for group in optimizer.param_groups:group['lr']=3e-5*min((step+1)/100,1.)
        for start in [0,16]:
            rows=[records[int(i)] for i in inputs['indices'][step,start:start+16]]
            batch={'lang_kv_cache':[tuple(torch.cat([r['cache'][layer][part] for r in rows]) for part in range(2)) for layer in range(14)],
                'lang_attn_mask':torch.cat([r['mask'] for r in rows]),'state_tokens':torch.cat([r['states'] for r in rows]),
                'action_gt':torch.cat([r['normalized'] for r in rows])}
            with torch.autocast('cpu',dtype=torch.bfloat16):loss=model.compute_loss(**batch)
            (loss/2).backward();losses.append(float(loss.detach()))
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
        average=sum(losses)/2
        report['updates'].append({'step':step+1,'loss':average,'historical_loss':historical[step]['flow_loss'],
            'loss_bitwise_equal':average==historical[step]['flow_loss'],'gradient_norm':float(norm),'seconds':time.monotonic()-begin})
        report['actual_optimizer_updates']=step+1;target.write_text(json.dumps(report,indent=2)+'\n')
        if (step+1)%50==0:torch.save(model.state_dict(),root/f'cpu_replay_step{step+1:06d}_weights.pt')
        print(json.dumps(report['updates'][-1]),flush=True)
    assert torch.equal(torch.get_rng_state(),torch.load(root/'cpu_math_rng250.pt',weights_only=True))
    expected=torch.load(prior/'weights_step_000250.pt',weights_only=True,mmap=True)
    mismatches=[name for name,value in model.state_dict().items() if not torch.equal(value,expected[name])]
    report.update(completed=True,all250_training_losses_bitwise_equal=all(row['loss_bitwise_equal'] for row in report['updates']),
        all292_step250_weights_bitwise_equal_to_original=not mismatches,weight_mismatch_names=mismatches,
        all_historical_source_hashes_still_match=all(hashlib.file_digest(Path(name).open('rb'),'sha256').hexdigest()==digest
            for name,digest in registered['source_sha256'].items()))
    target.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
