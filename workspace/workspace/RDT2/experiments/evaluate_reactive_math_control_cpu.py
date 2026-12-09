"""Closed-loop check of the CPU FM-Math training control, same scene53.

Qwen inference stays on the original CPU default backend. Only FM inference
is toggled, so the two same-scene trials are not independent success samples.
"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
from pathlib import Path
import torch
from accelerate import Accelerator
from torch.nn.attention import SDPBackend,sdpa_kernel
from models.rdt_runner import RDTRunner
from models.normalizer import LinearNormalizer
from experiments.rdt2_reactive_cpu_training import validation
from experiments.rdt2_sim.matched_cpu_rollout import run_rollouts


def main():
    assert torch.__version__=='2.7.1+cpu'
    torch.set_num_threads(16);torch.set_num_interop_threads(1)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/matched_reactive_training_20261116')
    training=json.loads((root/'cpu_math_training.json').read_text());assert training['completed'] and training['actual_optimizer_updates']==250
    target=root/'cpu_math_control_eval.json';assert not target.exists()
    weights=root/'cpu_math_step000250_weights.pt'
    config=json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    model=RDTRunner(config['action_dim'],config['pred_horizon'],
        {key:config[key] for key in ['rdt','act_adaptor','state_adaptor','noise_scheduler']},
        config['act_pos_emb_config'],state_dim=config['state_dim'],dtype=torch.float32).eval()
    model.load_state_dict(torch.load(weights,weights_only=True,mmap=True),strict=True)
    with torch.serialization.safe_globals([torch.nn.ParameterDict]):
        params=torch.load(root.parent.parent/'rvq/umi_normalizer_wo_downsample_indentity_rot.pt',weights_only=True,map_location='cpu')
    normalizer=LinearNormalizer();normalizer.params_dict=params;normalizer.requires_grad_(False)
    rows=torch.load(root.parent/'cpu_reactive_teacher_20261108/corrected_cpu_features.pt',weights_only=True,mmap=True)['heldout']
    report={'scope':__doc__,'completed':False,'weights_sha256':hashlib.file_digest(weights.open('rb'),'sha256').hexdigest(),
        'training_device':'CPU','actual_cpu_updates':250,'changed_training_setting':'FM SDPA Math instead of CPU Flash',
        'heldout':{},'rollout_reports':[],'source_sha256':{str(path):hashlib.file_digest(path.open('rb'),'sha256').hexdigest()
            for path in [Path(__file__),Path('experiments/rdt2_sim/matched_cpu_rollout.py')]}}
    for label,backends in [('default',[SDPBackend.FLASH_ATTENTION,SDPBackend.MATH]),('math',[SDPBackend.MATH])]:
        with sdpa_kernel(backends):report['heldout'][label]=validation(model,rows,normalizer,Accelerator(cpu=True))
        model.eval()
        output=root/f'cpu_math_weights_{label}_rollouts.json';assert not output.exists()
        arm={'scope':__doc__,'completed':False,'fm_attention_backend':label,'training_device':'CPU',
            'cpu_process_npu_access_denied':True,'actual_cpu_optimizer_updates':250,'weights':str(weights),
            'weights_sha256':report['weights_sha256'],'episodes':[],'queries':[]}
        run_rollouts(model,normalizer,[53],output,arm)
        arm['completed']=True;output.write_text(json.dumps(arm,indent=2)+'\n')
        report['rollout_reports'].append({'fm_attention_backend':label,'path':str(output),'episodes':arm['episodes']})
        target.write_text(json.dumps(report,indent=2)+'\n')
    assert all(hashlib.file_digest(Path(path).open('rb'),'sha256').hexdigest()==digest for path,digest in report['source_sha256'].items())
    report.update(completed=True,all_declared_sources_unchanged=True)
    target.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
