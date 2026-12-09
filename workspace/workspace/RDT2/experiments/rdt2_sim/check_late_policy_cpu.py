"""Independent CPU comparison on the last recorded query of each final episode.

No physics rerun, no model adjustment. Compare the original CPU policy to the
already executed native actions on exactly the native late-rollout RGB/noise.
"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from experiments.rdt2_sim.evaluate_cpu_policy import OriginalCPUPolicy
from experiments.rdt2_sim.bridge import decode_chunk


def main():
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/three_hour_20261108');phase='sim_finetuned_short_yaw_final_matrix_core'
    native=json.loads((root/(phase+'.json')).read_text());assert native['completed']
    assert all(hashlib.file_digest(open(p,'rb'),'sha256').hexdigest()==h for p,h in native['source_sha256'].items())
    policy=OriginalCPUPolicy('sim_finetuned_short_yaw');records=[];evidence=[]
    for seed in native['seeds']:
        query=max((r for r in native['policy_queries'] if r['seed']==seed),key=lambda r:r['query'])
        image=Path(query['image']);noise=torch.randn((1,24,20),generator=torch.Generator().manual_seed(20261108+seed*1000+query['query']))
        cpu=policy.predict(Image.open(image).convert('RGB'),'Lift the pot with both hands.',noise)
        data=np.load(image.parent/f'action_{query["query"]:03d}.npz');actual=torch.from_numpy(data['actions'])
        a,b=[policy.normalizer['action'].normalize(action).double() for action in [actual,cpu]]
        error=float((a-b).norm()/b.norm().clamp_min(1e-30));torch.testing.assert_close(a,b,atol=.04,rtol=.04);assert error<=.03
        targets=[decode_chunk(data['anchors'],action.numpy()) for action in [actual,cpu]]
        delta=np.stack([targets[0][i][:,:3,3]-targets[1][i][:,:3,3] for i in range(2)])
        record={'seed':seed,'query':query['query'],'image_sha256':hashlib.file_digest(image.open('rb'),'sha256').hexdigest(),
            'normalized_nrmse':error,'normalized_max_abs':float((a-b).abs().max()),
            'world_tcp_target_position_rmse_m':float(np.sqrt(np.mean(delta**2))),
            'gripper_width_mae_m':float((actual[:,[9,19]]-cpu[:,[9,19]]).abs().mean())}
        records.append(record);evidence.append({'seed':seed,'query':query['query'],'noise':noise,'cpu_actions':cpu,'executed_native_actions':actual})
        print(json.dumps(record),flush=True)
    target=root/'late_cpu_reference.pt';torch.save(evidence,target)
    report={'passed':True,'scope':__doc__,'cpu_process_npu_access_denied':True,'npu_executions':0,'cases':records,
        'trained_weights':native['trained_weights'],'model_or_physics_adjustments_performed':False,
        'evidence_sha256':hashlib.file_digest(target.open('rb'),'sha256').hexdigest(),
        'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in [Path(__file__),Path('experiments/rdt2_sim/evaluate_cpu_policy.py'),Path('models/rdt_runner.py'),*Path('models/rdt').glob('*.py')]}}
    (root/'late_cpu_numerics_audit.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
