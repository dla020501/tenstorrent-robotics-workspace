"""Record actual CPU autocast Euler dtypes, times and same-input actions."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import json
from pathlib import Path
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from models.rdt_runner import RDTRunner


def capture_time(module,inputs):
    module.sampling_times.append({'dtype':str(inputs[0].dtype),'value':inputs[0].float().tolist()})


def main():
    torch.set_num_threads(16)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/matched_reactive_training_20261116')
    target=root/'cpu_sampling.pt';assert not target.exists()
    prior=root.parent/'cpu_reactive_teacher_20261108'
    cfg=json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    model=RDTRunner(cfg['action_dim'],cfg['pred_horizon'],
        {key:cfg[key] for key in ['rdt','act_adaptor','state_adaptor','noise_scheduler']},
        cfg['act_pos_emb_config'],state_dim=cfg['state_dim'],dtype=torch.float32).eval()
    model.load_state_dict(torch.load(prior/'weights_step_000250.pt',weights_only=True,mmap=True))
    rows=torch.load(prior/'corrected_cpu_features.pt',weights_only=True,mmap=True)['heldout']
    given=torch.load(root/'evaluation_inputs.pt',weights_only=True)['heldout'][0]
    record=rows[0]
    report={'scope':__doc__,'key':record['key'],'times':{}}
    model.model.t_embedder.sampling_times=[]
    hook=model.model.t_embedder.register_forward_pre_hook(capture_time)
    outputs={}
    for label,backends in [('default',[SDPBackend.FLASH_ATTENTION,SDPBackend.MATH]),('math',[SDPBackend.MATH])]:
        model.model.t_embedder.sampling_times=[]
        with torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16),sdpa_kernel(backends):
            prediction=model.predict_action(lang_kv_cache=record['cache'],lang_attn_mask=record['mask'],
                state_tokens=record['states'],noisy_action=given['sampling_noise'])
        outputs[label]=prediction
        report['times'][label]=model.model.t_embedder.sampling_times
    hook.remove()
    torch.save({'predictions':outputs,'record':record,'noise':given['sampling_noise']},target)
    (root/'cpu_sampling.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
