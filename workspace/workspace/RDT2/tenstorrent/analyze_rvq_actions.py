"""CPU-only geometric audit of native RVQ and differing greedy trajectories."""
import hashlib
import json
from pathlib import Path
from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
from vqvae.models.vqvae import VQVAE


def action_metrics(actual,expected):
    a,b=actual.double(),expected.double()
    errors={}
    for name,indices in [('position',[0,1,2,10,11,12]),('gripper',[9,19])]:
        difference=a[...,indices]-b[...,indices]
        errors[name]={'rmse':float(difference.square().mean().sqrt()),'max_abs':float(difference.abs().max())}
    rotation=[]
    for start in [3,13]:
        ra,rb=[VQVAE.rot6d_to_mat(value[...,start:start+6]) for value in [a,b]]
        relative=ra.transpose(-1,-2)@rb
        cosine=((relative.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2).clamp(-1,1)
        skew=torch.stack([relative[...,2,1]-relative[...,1,2],relative[...,0,2]-relative[...,2,0],relative[...,1,0]-relative[...,0,1]],dim=-1)
        rotation.append(torch.atan2(skew.norm(dim=-1)/2,cosine))
    angle=torch.stack(rotation)
    errors['rotation']={'mean_radians':float(angle.mean()),'max_radians':float(angle.max()),
        'metric':'FP64 Gram-Schmidt using original 6D layout; atan2 angle avoids an acos epsilon floor'}
    return errors


def main():
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence')
    source=root/'rvq_decode_device/evidence.pt';reference=root/'rvq_decode_reference/evidence.pt'
    observed=torch.load(source,weights_only=True)
    expected={c['name']:c for c in torch.load(reference,weights_only=True)['cases']}
    comparisons={c['name']:action_metrics(c['actions'],expected[c['name']]['actions']) for c in observed}
    native=next(c for c in observed if c['name']=='native_greedy')
    cpu=expected['cpu_greedy']
    report={'audit_completed':True,'npu_executions':0,'same_id_decoder_errors':comparisons,
        'different_free_greedy_trajectories':action_metrics(native['actions'],cpu['actions']),
        'free_greedy_interpretation':'Different generated IDs after a common-prefix CPU BF16 maximum tie; this is whole-policy action drift, not same-input RVQ kernel error.',
        'cpu_free_greedy_equivalence_qualified':False,'robot_task_quality_qualified':False,
        'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in [Path(__file__),source,reference]}}
    (root/'rvq_decode_device/action_geometry.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
