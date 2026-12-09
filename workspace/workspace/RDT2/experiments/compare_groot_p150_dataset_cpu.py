"""Prepare the author's 50 recorded observations and run their CPU reference."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def main():
    root = Path('/data/s2/minseok/rdt2-assets/reference/changh95/groot_comparison_20261117')
    port = root/'port'
    outdir = root/'dataset_CPU';outdir.mkdir(exist_ok=True)
    assert not (outdir/'report.json').exists()
    os.environ['HF_HUB_CACHE'] = str(root/'hf/hub')
    os.environ['GR00T_TOKENIZER_DIR_N15'] = str(port/'code/gr00t_p150/assets/tokenizer/n15')
    sys.path.insert(0,str(port/'code'))
    sys.modules['ttnn'] = None
    from models.experimental.gr00t.common.preprocessing import Observation
    from models.experimental.gr00t.reference.model import Gr00tReference
    samples_dir = root/'dataset_samples'
    sample_meta = json.loads((samples_dir/'samples.json').read_text())
    samples = sample_meta['samples']
    assert len(samples) == 50
    torch.set_num_threads(16)
    torch.set_grad_enabled(False)
    model = Gr00tReference('n15',embodiment='gr1')
    groups = sample_meta['groups']
    predictions,normalized,truth,holds,ids,seconds = [],[],[],[],[],[]
    for sample in samples:
        obs = Observation(images={'ego_view':np.asarray(Image.open(samples_dir/sample['frame']).convert('RGB'))[None]},
            state={k:np.asarray(sample['state'][k],dtype=np.float64) for k in groups},
            instruction=sample['instruction'],embodiment_tag='gr1')
        noise = torch.tensor(sample['noise'],dtype=torch.float32).reshape(1,16,32)
        begin = time.monotonic()
        out = model.infer(obs,noise=noise)
        seconds.append(time.monotonic()-begin)
        predictions.append(np.concatenate([out.actions[k][0].numpy() for k in groups],axis=1))
        normalized.append(out.action_pred_normalized[0].numpy())
        truth.append(np.concatenate([np.asarray(sample['actions'][k]) for k in groups],axis=1))
        holds.append(np.tile(np.concatenate([np.asarray(sample['state'][k])[0] for k in groups]),(16,1)))
        ids.append(sample['id'])
        (outdir/'progress.json').write_text(json.dumps({'CPU_observations_complete':len(ids),'total':50,'seconds':sum(seconds)})+'\n')
        print(json.dumps({'row':len(ids),'id':sample['id'],'seconds':seconds[-1]}),flush=True)
    prediction,recorded,hold = np.stack(predictions),np.stack(truth),np.stack(holds)
    np.savez_compressed(outdir/'outputs.npz',ids=np.array(ids),actions=prediction,normalized=np.stack(normalized),
        recorded_actions=recorded,hold_actions=hold,seconds=np.array(seconds))
    report = {'completed':True,'scope':'fresh CPU inference on 50 prerecorded observations; no fresh NPU inference or closed-loop rollout',
        'samples':50,'episodes':5,'frames_per_episode':10,'noise_seed_base':1000,
        'CPU_arm_MSE_vs_recorded_next16':float(np.mean((prediction[:,:,:14]-recorded[:,:,:14])**2)),
        'hold_arm_MSE_vs_recorded_next16':float(np.mean((hold[:,:,:14]-recorded[:,:,:14])**2)),
        'CPU_seconds':sum(seconds),'fresh_NPU_executions':0,'robot_rollouts_executed':0,
        'checkpoint':json.loads((root/'weights_verified.json').read_text()),
        'dataset_revision':json.loads((root/'dataset_manifest.json').read_text())['revision']}
    report['torch'] = torch.__version__
    report['extraction_torch'] = sample_meta['torch']
    (outdir/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
