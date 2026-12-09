"""Run the same PyTorch gather on the bundled real log probabilities without a full model."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import torch
def hash_numpy(a):return hashlib.sha256(a.tobytes()).hexdigest()
base=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--prepare',action='store_true',help='Regenerate fixture from the recorded action-token hidden states and weight. Published archive already includes the fixture.')
parser.add_argument('--cpu-only',action='store_true')
args=parser.parse_args()
if args.prepare:
 import json
 torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
 f=torch.load(base/'strict/features.pt',weights_only=True)
 logits=torch.nn.functional.linear(f['x'],f['w'])
 assert hash_numpy(logits.numpy())==json.loads((base/'logsoftmax-split.json').read_text())['inputs_sha256']
 np.savez_compressed(base/'selected-token-fixture.npz',logp=logits.log_softmax(-1).numpy(),indices=f['targets'].unsqueeze(-1).numpy())
fixture=np.load(base/'selected-token-fixture.npz');print('sha256',[(k,hash_numpy(fixture[k])) for k in fixture])
logp=torch.from_numpy(fixture['logp']);idx=torch.from_numpy(fixture['indices'])
def score(v,i):return torch.gather(v,dim=-1,index=i)
reference=score(logp,idx);print('CPU',reference.shape,reference.min().item(),reference.max().item())
if not args.cpu_only:
 import torch_xla
 device=torch_xla.device()
 vl=logp.to(device);vi=idx.to(device)
 torch_xla.sync(wait=True)
 returned_v=vl.cpu();returned_i=vi.cpu()
 result=score(vl,vi).cpu()
 counters=dict(input_values_roundtrip_exact=bool(torch.equal(returned_v,logp)),input_indices_roundtrip_exact=bool(torch.equal(returned_i,idx)),input_logp_sha256=hash_numpy(logp.numpy()),indices_sha256=hash_numpy(idx.numpy()),dtype_values=str(vl.dtype),dtype_indices=str(vi.dtype))
 print('roundtrip',counters)
 diff=(reference-result).abs();print('MAE',diff.mean().item(),'max_abs',diff.max().item())
 idx=tuple(torch.unravel_index(diff.argmax(),diff.shape));print('worst',idx,reference[idx].item(),result[idx].item())
 if not args.cpu_only:
  from pcie import check
  from torch_xla.debug import metrics
  counters.update(device=check(),fallback_ops=metrics.executed_fallback_ops(),max_abs=diff.max().item(),mae=diff.mean().item(),worst_index=[int(k) for k in idx],cpu_at_worst=reference[idx].item(),npu_at_worst=result[idx].item())
  (base/'gather-roundtrip.json').write_text(json.dumps(counters,indent=2))
