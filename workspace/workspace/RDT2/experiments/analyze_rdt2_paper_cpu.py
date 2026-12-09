"""Interpret recorded CPU action errors against a valid stationary baseline."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
from pathlib import Path
import torch
from accelerate import Accelerator
from rdt.sample import compute_action_errors
from data.umi.pose_util import rot6d_to_mat_torch


def main():
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/paper_cpu_20261108')
    evidence=torch.load(root/'rdt2_cpu_predictions.pt',map_location='cpu',weights_only=True)
    accelerator=Accelerator(cpu=True);records=[];seen=set()
    for item in evidence:
        if item['key'] in seen:continue
        seen.add(item['key']);target=item['target_actions'];assert target.shape==(1,24,20)
        baseline=torch.zeros_like(target).reshape(1,24,2,10)
        baseline[...,3]=1;baseline[...,7]=1;baseline[...,9]=.044
        baseline=baseline.reshape_as(target)
        matrices=rot6d_to_mat_torch(target.reshape(1,24,2,10)[...,3:9])
        torch.testing.assert_close(matrices.transpose(-2,-1)@matrices,torch.eye(3).expand_as(matrices),atol=1e-5,rtol=1e-5)
        metrics=compute_action_errors(accelerator,baseline,target,2)
        records.append({'key':item['key'],**metrics})
    summary={key:sum(row[key] for row in records)/len(records) for key in ['action_mse_error','action_mse_error_pos','action_geodesic_error_rot','action_mse_error_width']}
    summary.update(position_rmse_m=summary['action_mse_error_pos']**.5,gripper_width_rmse_m=summary['action_mse_error_width']**.5)
    report={'scope':__doc__,'learned_policy':False,'samples':len(records),'definition':'Zero future displacement,identity relative rotation,fixed44mm gripper opening.No ground-truth state used as predictor input.',
        'source_sha256':hashlib.file_digest(Path(__file__).open('rb'),'sha256').hexdigest(),'records':records,'summary':summary,
        'interpretation':'A small offline action error alone is not task success.Compare against stationary motion because sampled frames can be near stationary.'}
    assert len(records)==32
    (root/'rdt2_stationary_baseline.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
