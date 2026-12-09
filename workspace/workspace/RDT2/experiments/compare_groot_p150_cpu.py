"""Run the unmodified GR00T port CPU oracle with its exact shipped demo noise."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def metrics(actual, expected):
    a, b = np.asarray(actual,dtype=np.float64).reshape(-1),np.asarray(expected,dtype=np.float64).reshape(-1)
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    return {'PCC':float(np.corrcoef(a,b)[0,1]),'NRMSE':float(np.linalg.norm(a-b)/np.linalg.norm(b)),
            'max_abs':float(np.abs(a-b).max()),'MSE':float(np.mean((a-b)**2)),
            'bitwise_equal':bool(np.array_equal(a,b))}


def main():
    root = Path('/data/s2/minseok/rdt2-assets/reference/changh95/groot_comparison_20261117')
    port = root/'port'
    assert (root/'weights_verified.json').exists()
    outdir = root/'CPU';outdir.mkdir(exist_ok=True)
    assert not (outdir/'report.json').exists()
    os.environ['HF_HUB_CACHE'] = str(root/'hf/hub')
    os.environ['GR00T_TOKENIZER_DIR_N15'] = str(port/'code/gr00t_p150/assets/tokenizer/n15')
    sys.path.insert(0,str(port/'code'))
    sys.modules['ttnn'] = None
    from models.experimental.gr00t.common.preprocessing import Observation
    from models.experimental.gr00t.reference.model import Gr00tReference
    torch.set_num_threads(16)
    torch.set_grad_enabled(False)
    demo = port/'code/gr00t_p150/demo/n15'
    obsmeta = json.loads((demo/'observation.json').read_text())
    observation = Observation(
        images={k:np.stack([np.asarray(Image.open(demo/name).convert('RGB')) for name in files])
                for k,files in obsmeta['cameras'].items()},
        state={k:np.asarray(v,dtype=np.float64) for k,v in obsmeta['state'].items()},
        instruction=obsmeta['instruction'],embodiment_tag=obsmeta['embodiment'])
    noise_meta = json.loads((demo/'noise.json').read_text())
    noise = torch.tensor(noise_meta['data'],dtype=torch.float32).reshape(noise_meta['shape'])
    expected = json.loads((demo/'expected.json').read_text())
    sources = {str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
               for folder in ['common','reference'] for p in sorted((port/'code/models/experimental/gr00t'/folder).glob('*.py'))}
    start = time.monotonic()
    reference = Gr00tReference('n15',embodiment='gr1')
    print('CPU model loaded '+str(time.monotonic()-start),flush=True)
    result = reference.infer(observation,noise=noise,return_taps=True)
    groups = expected['action_groups']
    actual = np.concatenate([result.actions[k][0].numpy() for k in groups],axis=1)
    golden = np.concatenate([np.asarray(expected['actions'][k]) for k in groups],axis=1)
    gpu = np.concatenate([np.asarray(expected['bf16_official']['actions'][k]) for k in groups],axis=1)
    np.savez_compressed(outdir/'outputs.npz',actions=actual,normalized=result.action_pred_normalized.numpy(),
        noise=noise.numpy(),input_ids=result.inputs.input_ids.numpy(),golden_actions=golden,GPU_BF16_published_actions=gpu)
    torch.save({'taps':result.taps,'features':result.backbone_features,
                'inputs':result.inputs.golden_inputs()},outdir/'trace.pt')
    report = {'completed':True,'completed_utc':datetime.now(timezone.utc).isoformat(),
        'scope':'fresh CPU FP32 execution of unmodified port; published official FP32 CPU and BF16 GPU demo outputs; no fresh NPU execution',
        'checkpoint':json.loads((root/'weights_verified.json').read_text()),'port_revision':json.loads((root/'hf_metadata.json').read_text())['sha'],
        'CPU_vs_official_FP32_CPU':metrics(actual,golden),'CPU_vs_published_official_BF16_GPU':metrics(actual,gpu),
        'CPU_normalized_vs_official_FP32_CPU':metrics(result.action_pred_normalized[0,:,:26].numpy(),expected['action_pred_valid']),
        'per_group_CPU_vs_official_FP32_CPU':{k:metrics(result.actions[k][0].numpy(),expected['actions'][k]) for k in groups},
        'author_published_NPU_statistics_only':expected['device_reference'],
        'torch':torch.__version__,'timing':result.timing,'source_sha256':sources,
        'noise_sha256':hashlib.sha256(noise.numpy().tobytes()).hexdigest(),
        'fresh_NPU_executions':0,'robot_rollouts_executed':0}
    assert all(hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()==sha for p,sha in sources.items())
    (outdir/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k in ['CPU_vs_official_FP32_CPU','CPU_vs_published_official_BF16_GPU','timing']}),flush=True)


if __name__ == '__main__':
    main()
