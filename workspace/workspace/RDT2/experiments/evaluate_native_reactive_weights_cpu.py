"""Evaluate genuinely NPU-trained weights on CPU, separating weight quality.

The historical CPU250 rollout remains the comparator. This runs CPU neural
inference only; it does not add CPU training updates or use an NPU fallback.
"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
from pathlib import Path
import torch
from accelerate import Accelerator
from models.normalizer import LinearNormalizer
from models.rdt_runner import RDTRunner
from experiments.rdt2_reactive_cpu_training import validation
from experiments.rdt2_sim.matched_cpu_rollout import run_rollouts


def main():
    assert torch.__version__=='2.7.1+cpu'
    torch.set_num_threads(16);torch.set_num_interop_threads(1)
    assets=Path('/data/s2/minseok/rdt2-assets');root=assets/'evidence/matched_reactive_training_20261116'
    prior=root.parent/'cpu_reactive_teacher_20261108'
    training=json.loads((root/'training.json').read_text());assert training['completed'] and training['actual_optimizer_updates']==250
    weights=root/'native_step000250_weights.pt';target=root/'cpu_rollouts_native_weights.json';assert not target.exists()
    report={'scope':__doc__,'completed':False,'stage':'loading CPU policy','training_device':'NPU PCI5',
        'actual_native_optimizer_updates':250,'cpu_optimizer_updates':0,'weights':str(weights),
        'weights_sha256':hashlib.file_digest(weights.open('rb'),'sha256').hexdigest(),
        'cpu_process_npu_access_denied':True,'episodes':[],'queries':[]}
    target.write_text(json.dumps(report,indent=2)+'\n')
    config=json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    model=RDTRunner(config['action_dim'],config['pred_horizon'],
        {key:config[key] for key in ['rdt','act_adaptor','state_adaptor','noise_scheduler']},
        config['act_pos_emb_config'],state_dim=config['state_dim'],dtype=torch.float32).eval()
    with torch.serialization.safe_globals([torch.nn.ParameterDict]):
        params=torch.load(assets/'rvq/umi_normalizer_wo_downsample_indentity_rot.pt',weights_only=True,map_location='cpu')
    normalizer=LinearNormalizer();normalizer.params_dict=params;normalizer.requires_grad_(False)
    records=torch.load(prior/'corrected_cpu_features.pt',weights_only=True,mmap=True)
    accelerator=Accelerator(cpu=True)
    report['heldout']={}
    for label,path in [('cpu250',prior/'weights_step_000250.pt'),('npu250',weights)]:
        model.load_state_dict(torch.load(path,weights_only=True,mmap=True),strict=True)
        metrics=validation(model,records['heldout'],normalizer,accelerator)
        report['heldout'][label]=metrics;model.eval()
        target.write_text(json.dumps(report,indent=2)+'\n')
        if label=='cpu250':
            historical=next(row for row in json.loads((prior/'training.json').read_text())['validation'] if row['step']==250)
            assert metrics['normalized_action_mse']==historical['normalized_action_mse']
    del records
    report['fm_attention_backend']='default'
    run_rollouts(model,normalizer,[53,41,67,1201,1213,1217,1223,1229],target,report)
    report.update(completed=True,stage='NPU-trained weights CPU validation complete')
    target.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
