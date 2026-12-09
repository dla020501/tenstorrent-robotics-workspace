"""Use NVIDIA's unmodified N1.5 policy and model constructors on identical real data."""
import hashlib
import importlib.metadata
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torchvision
import torch_xla
from PIL import Image
from pcie import check

ROOT = Path(__file__).resolve().parent
ASSETS = Path(os.environ.get('GROOT_ASSETS', '/data/s2/minseok/rdt2-assets/reference/changh95/groot_comparison_20261117'))
SOURCE = ROOT / 'author'
MODE = sys.argv[1]
assert MODE in ('cpu', 'stock')
sys.path[:0] = [str(p) for p in (ROOT/'deps', SOURCE, ROOT/'pytorch3d-src',
                                Path(os.environ.get('HF4_DEPS','/data/s2/minseok/ttest-fresh/deps')))]
torch.set_num_threads(2)
torch.set_float32_matmul_precision('highest')
idx = json.loads((ROOT/'fixture/weights_verified.json').read_text())
checkpoint = Path(os.environ.get('GROOT_CHECKPOINT', ASSETS/'hf/hub/models--nvidia--GR00T-N1.5-3B/snapshots'/idx['revision']))
assert all((checkpoint/shard['file']).stat().st_size == shard['bytes'] for shard in idx['verified_shards'])
raw = json.loads((ROOT/'fixture/observation.json').read_text())
torch.manual_seed(raw['seed'])
frame_path = ROOT/'fixture'/Path(raw['frame']).name
obs = {'video.ego_view': np.asarray(Image.open(frame_path).convert('RGB'))[None],
       'annotation.human.action.task_description': [raw['instruction']]}
obs.update({'state.' + k: np.array(v, dtype=np.float32) for k,v in raw['state'].items()})
dev = torch.device('cpu') if MODE == 'cpu' else torch_xla.device()
result = {
    'arm': MODE, 'torch_version': torch.__version__, 'transformers': importlib.metadata.version('transformers'),
    'nvidia_source_commit': '4af2b622892f7dcb5aae5a3fb70bcb02dc217b96',
    'checkpoint': idx, 'seed': raw['seed'], 'observation': {'id':raw['id'], 'episode':raw['episode'],
    'step':raw['step'], 'image_sha256': hashlib.sha256(frame_path.read_bytes()).hexdigest(),
    'image_shape': list(obs['video.ego_view'].shape),
    'instruction': raw['instruction'], 'state_shapes':{k:list(v.shape) for k,v in obs.items() if k.startswith('state.')},
    'state_sha256':hashlib.sha256(b''.join(obs['state.'+k].tobytes() for k in sorted(raw['state']))).hexdigest()},
    'device': str(dev), 'pcie': check() if MODE=='stock' else None, 'trials': {}
}
def attempt(name, function):
    entry = result['trials'][name] = dict(stage='pending', status='started', weights_loaded=False,
                                         model_moved=False, action_returned=False, training_loss_returned=False)
    t = time.monotonic()
    try:
        function(entry)
        entry['status'] = 'returned'
    except Exception as exc:
        entry.update(status='exception',error_type=type(exc).__name__,error=str(exc),
                     traceback=traceback.format_exc())
    entry['elapsed_seconds']=time.monotonic()-t
def full(entry):
    entry['stage'] = 'import author policy and data config'
    from gr00t.model.policy import Gr00tPolicy
    from gr00t.experiment.data_config import FourierGr1ArmsOnlyDataConfig
    entry['stage'] = 'build author data config and modality transform'
    cfg = FourierGr1ArmsOnlyDataConfig()
    transform = cfg.transform()
    entry['stage'] = 'construct original Gr00tPolicy with author default BF16'
    policy = Gr00tPolicy(str(checkpoint), 'gr1', cfg.modality_config(), transform, device=str(dev))
    entry.update(weights_loaded=True,model_moved=True,stage='call original Gr00tPolicy.get_action')
    action = policy.get_action(obs)
    entry.update(action_returned=True,action={k: np.array(v).tolist() for k,v in action.items()})
def core(entry, dtype):
    entry['stage']='import original GR00T_N1_5'
    from gr00t.model.gr00t_n1 import GR00T_N1_5
    entry['stage']='construct original GR00T_N1_5.from_pretrained'
    model=GR00T_N1_5.from_pretrained(str(checkpoint),torch_dtype=dtype)
    entry.update(weights_loaded=True,stage='transfer full model')
    model.to(dev)
    entry.update(model_moved=True,stage='model available')
attempt('policy_default_bf16',full)
attempt('core_fp32',lambda trial: core(trial,torch.float32))
attempt('core_bf16',lambda trial: core(trial,torch.bfloat16))
if MODE=='stock':
    result['pcie_end']=check()
    from torch_xla.debug import metrics
    result['executed_cpu_fallback_ops']=metrics.executed_fallback_ops()
out=ROOT/f'{MODE}.json'
out.write_text(json.dumps(result,indent=2)+'\n')
for n,t in result['trials'].items(): print(MODE,n,t['stage'],t['status'],t.get('error'),flush=True)
