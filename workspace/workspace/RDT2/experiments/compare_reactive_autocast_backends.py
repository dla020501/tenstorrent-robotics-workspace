"""Separate CPU Flash-vs-Math gradient differences from NPU implementation error."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import json
from pathlib import Path
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from models.rdt_runner import RDTRunner


def main():
    torch.set_num_threads(16)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/matched_reactive_training_20261116')
    target=root/'cpu_math_first_step.pt';assert not target.exists()
    data=torch.load(root/'cpu_first_step.pt',weights_only=True,mmap=True)
    rng=torch.load(root/'historical_training_inputs.pt',weights_only=True,mmap=True)
    records=torch.load(root.parent/'cpu_reactive_teacher_20261108/corrected_cpu_features.pt',weights_only=True,mmap=True)['train']
    cfg=data['config']
    model=RDTRunner(cfg['action_dim'],cfg['pred_horizon'],
        {key:cfg[key] for key in ['rdt','act_adaptor','state_adaptor','noise_scheduler']},
        cfg['act_pos_emb_config'],state_dim=cfg['state_dim'],dtype=torch.float32)
    model.load_state_dict(torch.load(data['initial_weights'],weights_only=True,mmap=True,map_location='cpu'))
    torch.set_rng_state(rng['rng_start'])
    losses=[]
    with sdpa_kernel(SDPBackend.MATH):
        for start in [0,16]:
            rows=[records[int(i)] for i in rng['indices'][0,start:start+16]]
            inputs={'lang_kv_cache':[tuple(torch.cat([r['cache'][layer][part] for r in rows]) for part in range(2)) for layer in range(14)],
                'lang_attn_mask':torch.cat([r['mask'] for r in rows]),'state_tokens':torch.cat([r['states'] for r in rows]),
                'action_gt':torch.cat([r['normalized'] for r in rows])}
            with torch.autocast('cpu',dtype=torch.bfloat16):loss=model.compute_loss(**inputs)
            (loss/2).backward();losses.append(float(loss.detach()))
    grads={name:p.grad.clone() for name,p in model.named_parameters() if p.grad is not None}
    torch.save({'gradients':grads,'loss':sum(losses)/2},target)
    native=torch.load(root/'native_first_step.pt',weights_only=True,mmap=True)
    report={'scope':__doc__,'cpu_math_loss':sum(losses)/2,'gradient_errors':{}}
    for name,math in grads.items():
        flash=data['gradients'][name].double();math=math.double();npu=native['gradients'][name].double()
        report['gradient_errors'][name]={'cpu_default_vs_math':float((flash-math).norm()/math.norm().clamp_min(1e-30)),
            'npu_vs_math':float((npu-math).norm()/math.norm().clamp_min(1e-30))}
    for label in ['cpu_default_vs_math','npu_vs_math']:
        rows=report['gradient_errors'];report[label]={'maximum_nrmse':max(row[label] for row in rows.values()),
            'failed_1e_minus3':[name for name,row in rows.items() if row[label]>1e-3]}
    (root/'attention_backend_comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({key:val for key,val in report.items() if key!='gradient_errors'},indent=2),flush=True)


if __name__=='__main__':main()
