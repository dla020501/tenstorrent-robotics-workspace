"""CPU-only pairing audit of initial observations, noise contracts and actions.

Only each seed's first chunk has guaranteed identical observations. Subsequent
closed-loop actions see different images and are not numerical equivalence tests.
"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from models.normalizer.normalizer import LinearNormalizer
from experiments.rdt2_sim.bridge import decode_chunk


def main():
    torch.set_num_threads(1)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/three_hour_20261108')
    path=root.parent.parent/'rvq/umi_normalizer_wo_downsample_indentity_rot.pt'
    with torch.serialization.safe_globals([torch.nn.ParameterDict]):params=torch.load(path,weights_only=True,map_location='cpu')
    normalizer=LinearNormalizer();normalizer.params_dict=params;normalizer.requires_grad_(False)
    records=[];pending=[];inputs={}
    for native,cpu in [('pretrained','cpu_pretrained'),('pretrained_matrix_core','cpu_pretrained'),
                       ('real_finetuned_matrix_core','cpu_real_finetuned'),('sim_finetuned_matrix_core','cpu_sim_finetuned'),
                       ('sim_finetuned_low_lr_matrix_core','cpu_sim_finetuned_low_lr'),('sim_finetuned_short_yaw_matrix_core','cpu_sim_finetuned_short_yaw')]:
        paths=[root/(phase+'.json') for phase in [native,cpu]]
        if not all(p.exists() for p in paths):pending.append([native,cpu]);continue
        reports=[json.loads(p.read_text()) for p in paths]
        if not all(r['completed'] for r in reports):pending.append([native,cpu]);continue
        inputs.update({p.name:hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths})
        for report in reports:
            assert [e['seed'] for e in report['episodes']]==[11,29,47]
            assert sum(e['policy_queries'] for e in report['episodes'])==len(report['policy_queries'])
            assert all(e['steps']==600 or e['stable_success'] for e in report['episodes'])
        for seed in [11,29,47]:
            directories=[root/f'simulation/{phase}/seed_{seed}' for phase in [native,cpu]]
            hashes=[hashlib.file_digest((d/'observation_000.jpg').open('rb'),'sha256').hexdigest() for d in directories]
            assert hashes[0]==hashes[1],(native,cpu,seed,'different initial images')
            episodes=[next(e for e in r['episodes'] if e['seed']==seed) for r in reports]
            assert episodes[0]['initial_state_qpos']==episodes[1]['initial_state_qpos']
            actions=[torch.from_numpy(np.load(d/'action_000.npz')['actions']) for d in directories]
            anchors=[np.load(d/'action_000.npz')['anchors'] for d in directories]
            assert np.array_equal(anchors[0],anchors[1])
            targets=[decode_chunk(anchors[0],action.numpy()) for action in actions]
            tcp_difference=np.stack([targets[0][arm][:,:3,3]-targets[1][arm][:,:3,3] for arm in range(2)])
            actual,expected=[normalizer['action'].normalize(a).double() for a in actions]
            error=float((actual-expected).norm()/expected.norm().clamp_min(1e-30))
            torch.testing.assert_close(actual,expected,atol=.04,rtol=.04);assert error<=.03
            records.append({'native':native,'cpu':cpu,'seed':seed,'same_initial_image_sha256':hashes[0],
                'same_initial_physics_state':True,'common_noise_seed':20261108+seed*1000,
                'first_chunk_normalized_nrmse':error,'first_chunk_normalized_max_abs':float((actual-expected).abs().max()),
                'first_chunk_world_tcp_target_position_rmse_m':float(np.sqrt(np.mean(tcp_difference**2))),
                'first_chunk_umi_position_rmse_m':float((actions[0][:,[0,1,2,10,11,12]]-actions[1][:,[0,1,2,10,11,12]]).square().mean().sqrt()),
                'first_chunk_gripper_width_mae_m':float((actions[0][:,[9,19]]-actions[1][:,[9,19]]).abs().mean()),
                'native_success':episodes[0]['success'],'cpu_success':episodes[1]['success'],
                'native_stable_success':episodes[0]['stable_success'],'cpu_stable_success':episodes[1]['stable_success']})
    report={'passed':True,'scope':__doc__,'npu_executions':0,'pairs':records,'pending':pending,
        'full_rollout_bitwise_identity_claimed':False,'all_requested_pairs_complete':not pending,
        'input_reports_sha256':inputs,'audit_source_sha256':hashlib.file_digest(Path(__file__).open('rb'),'sha256').hexdigest()}
    (root/'rollout_pair_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
