"""Posthoc scene53: same NPU250 weights with CPU FP32 FM inference.

No additional training. Qwen remains the original CPU BF16 default backbone.
The primary matched BF16-autocast failure is preserved separately.
"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
from pathlib import Path
import torch
from models.rdt_runner import RDTRunner
from models.normalizer import LinearNormalizer
from experiments.rdt2_sim.matched_cpu_rollout import run_rollouts


def main():
    assert torch.__version__=='2.7.1+cpu'
    torch.set_num_threads(16);torch.set_num_interop_threads(1)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/matched_reactive_training_20261116')
    target=root/'npu250_cpu_fp32_rollout.json';assert not target.exists()
    weights=root/'native_step000250_weights.pt'
    cfg=json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    model=RDTRunner(cfg['action_dim'],cfg['pred_horizon'],
        {key:cfg[key] for key in ['rdt','act_adaptor','state_adaptor','noise_scheduler']},
        cfg['act_pos_emb_config'],state_dim=cfg['state_dim'],dtype=torch.float32).eval()
    model.load_state_dict(torch.load(weights,weights_only=True,mmap=True),strict=True)
    with torch.serialization.safe_globals([torch.nn.ParameterDict]):
        params=torch.load(root.parent.parent/'rvq/umi_normalizer_wo_downsample_indentity_rot.pt',weights_only=True,map_location='cpu')
    normalizer=LinearNormalizer();normalizer.params_dict=params;normalizer.requires_grad_(False)
    report={'scope':__doc__,'completed':False,'weights':str(weights),
        'weights_sha256':hashlib.file_digest(weights.open('rb'),'sha256').hexdigest(),
        'fm_attention_backend':'default','fm_precision':'fp32','Qwen_attention_backend':'CPU default',
        'posthoc_diagnostic':True,'training_device':'NPU','actual_native_training_updates':250,
        'CPU_training_updates':0,'training_updates_added':0,'episodes':[],'queries':[],
        'cpu_process_npu_access_denied':True,'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
            for p in [Path(__file__),Path('experiments/rdt2_sim/matched_cpu_rollout.py')]}}
    run_rollouts(model,normalizer,[53],target,report)
    assert all(hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()==digest for p,digest in report['source_sha256'].items())
    report['completed']=True;target.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
