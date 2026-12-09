"""CPU-only final-seed action and physical TCP-target comparison, first chunks only."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from experiments.rdt2_sim.bridge import decode_chunk
from models.normalizer.normalizer import LinearNormalizer


def main():
    root=Path('/data/s2/minseok/rdt2-assets/evidence/three_hour_20261108');phase='sim_finetuned_short_yaw_final_matrix_core'
    native=json.loads((root/(phase+'.json')).read_text());assert native['completed']
    assert len(native['final_initial_cpu_comparisons'])==5 and all(r['same_image_state_noise'] for r in native['final_initial_cpu_comparisons'])
    reference=json.loads((root/'short_yaw_final_cpu_reference.json').read_text());assert reference['completed'] and reference['trained_weights']==native['trained_weights']
    cases=torch.load(root/'short_yaw_final_cpu_reference.pt',weights_only=True,map_location='cpu')
    with torch.serialization.safe_globals([torch.nn.ParameterDict]):params=torch.load(root.parent.parent/'rvq/umi_normalizer_wo_downsample_indentity_rot.pt',weights_only=True,map_location='cpu')
    normalizer=LinearNormalizer();normalizer.params_dict=params;normalizer.requires_grad_(False);records=[]
    for case in cases:
        directory=root/f'simulation/{phase}/seed_{case["seed"]}'
        assert hashlib.file_digest((directory/'observation_000.jpg').open('rb'),'sha256').hexdigest()==case['image_sha256']
        data=np.load(directory/'action_000.npz');actual=torch.from_numpy(data['actions']);expected=case['actions']
        normalized=[normalizer['action'].normalize(action).double() for action in [actual,expected]]
        error=float((normalized[0]-normalized[1]).norm()/normalized[1].norm().clamp_min(1e-30))
        torch.testing.assert_close(normalized[0],normalized[1],atol=.04,rtol=.04);assert error<=.03
        targets=[decode_chunk(data['anchors'],action.numpy()) for action in [actual,expected]]
        delta=np.stack([targets[0][i][:,:3,3]-targets[1][i][:,:3,3] for i in range(2)])
        records.append({'seed':case['seed'],'normalized_nrmse':error,
            'world_tcp_target_position_rmse_m':float(np.sqrt(np.mean(delta**2))),
            'gripper_width_mae_m':float((actual[:,[9,19]]-expected[:,[9,19]]).abs().mean())})
    report={'passed':True,'scope':__doc__,'npu_executions':0,'cases':records,'full_cpu_final_rollouts_performed':False,
        'maximum_normalized_nrmse':max(r['normalized_nrmse'] for r in records),
        'maximum_case_world_tcp_target_position_rmse_m':max(r['world_tcp_target_position_rmse_m'] for r in records),
        'audit_source_sha256':hashlib.file_digest(Path(__file__).open('rb'),'sha256').hexdigest()}
    (root/'final_numerics_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
