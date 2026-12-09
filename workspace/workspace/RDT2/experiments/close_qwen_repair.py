"""Audit Qwen operator repairs, preserved failure cases and actual development rollouts."""
import hashlib
import json
from datetime import datetime,timezone
from pathlib import Path


def main():
    import torch
    import numpy as np
    torch.set_num_threads(8)
    evidence=Path('/data/s2/minseok/rdt2-assets/evidence');root=evidence/'qwen_repair_20261112'
    experimental=json.loads((root/'repaired_rollouts.json').read_text())
    production=json.loads((root/'production_rollout.json').read_text())
    assert experimental['completed'] and production['completed']
    archived={str(Path('tenstorrent',name)):root/'production_before'/name for name in ['vision_fp32.py','ttml_qwen_vision.py']}
    for label,report in [('experimental',experimental),('production',production)]:
        for name,digest in report['source_sha256'].items():
            source=archived.get(name,Path(name)) if label=='experimental' else Path(name)
            assert hashlib.file_digest(source.open('rb'),'sha256').hexdigest()==digest,(label,name)
    cpu=json.loads((evidence/'cpu_reactive_teacher_20261108/cpu_trained_rollouts.json').read_text())
    cpu53=next(row for row in cpu['episodes'] if row['seed']==53)
    weightfile=Path(production['weights'])
    actual=torch.load(weightfile,weights_only=True,map_location='cpu',mmap=True)
    selected=torch.load(evidence/'cpu_reactive_teacher_20261108/best_weights.pt',weights_only=True,map_location='cpu',mmap=True)
    assert len(actual)==len(selected)==292 and all(torch.equal(actual[name],selected[name]) for name in actual)
    initial_image=Path(cpu53['video']).parent/'observation_000.jpg'
    for report in [experimental,production]:
        row=report['episodes'][0]
        assert row['seed']==53 and row['initial_state_qpos']==cpu53['initial_state_qpos']
        image=Path(row['video']).parent/'observation_000.jpg'
        assert hashlib.file_digest(image.open('rb'),'sha256').hexdigest()==hashlib.file_digest(initial_image.open('rb'),'sha256').hexdigest()
        assert row['stable_success'] and row['max_consecutive_lift_and_both_grasp_frames']>=15
    assert len(production['recorded_action_checks'])==3 and all(row['bitwise_equal_to_successful_experimental_policy'] for row in production['recorded_action_checks'])
    first=Path(experimental['episodes'][0]['video']).parent;second=Path(production['episodes'][0]['video']).parent
    chunks=experimental['episodes'][0]['policy_queries'];assert production['episodes'][0]['policy_queries']==chunks
    for query in range(chunks):
        a=np.load(first/f'action_{query:03d}.npz');b=np.load(second/f'action_{query:03d}.npz')
        assert np.array_equal(a['actions'],b['actions']) and np.array_equal(a['anchors'],b['anchors'])
    for query in range(chunks+1):
        assert (first/f'observation_{query:03d}.jpg').read_bytes()==(second/f'observation_{query:03d}.jpg').read_bytes()
    original=json.loads((evidence/'native_cpu_weights_20261108/native_rollouts.json').read_text())
    original53=next(row for row in original['episodes'] if row['seed']==53)
    math=json.loads((evidence/'native_cpu_weights_20261108/cpu_math_scene53.json').read_text());assert math['completed']
    rows=[]
    for label,row in [('CPU default',cpu53),('CPU Math',math['episodes'][0]),('Original accelerated NPU',original53),('Repaired NPU experimental',experimental['episodes'][0]),('Repaired default NativeFMPolicy',production['episodes'][0])]:
        rows.append({'path':label,'stable_success':row['stable_success'],'max_lift_m':row['max_lift_m'],'steps':row['steps'],'video':row['video']})
    candidates=json.loads((root/'repair_candidates.json').read_text())
    gelu=json.loads((root/'production_gelu_vjp.json').read_text());assert gelu['passed']
    assert experimental['all_registered_numeric_gates_passed']
    reports=['repaired_rollouts.json','production_rollout.json','production_gelu_vjp.json','repair_candidates.json','local_operator_comparison.json','nonlinear_comparison.json','cpu_math_backend.json','production_fix.patch']
    output={'completed':True,'updated_utc':datetime.now(timezone.utc).isoformat(),'scope':__doc__,
        'production_code_changed':['tenstorrent/vision_fp32.py','tenstorrent/ttml_qwen_vision.py'],
        'SDK_files_changed_this_repair':0,'CPU250_policy_weights_bitwise_equal_to_original_selected_CPU_weights_all292':True,
        'weights_sha256':hashlib.file_digest(weightfile.open('rb'),'sha256').hexdigest(),
        'same_seed_initial_JPEG_and_qpos_as_original_CPU_success':True,
        'recorded_production_actions_bitwise_equal_at_queries':[0,6,11],
        'all_production_rollout_action_chunks_and_TCP_anchors_bitwise_equal_to_candidate':chunks,
        'all_production_rollout_camera_JPEGs_byte_identical_to_candidate':chunks+1,
        'additional_policy_training_updates':0,'diagnostic_optimizer_step_not_used_in_policy':1,
        'rollout_comparison_same_development_scene53':rows,'rollout_counts_are_not_independent_trials':True,
        'old8_fixed_input_comparisons_passed':True,
        'max_fixed_input_nrmse_vs_original_CPU_fp32':max(row['vs_cpu_fp32_normalized_nrmse'] for row in experimental['comparisons']),
        'separate_known_failure_input_recheck':candidates['rows'][-1],
        'GELU_forward_and_arbitrary_VJP_passed_BF16_and_FP32':True,
        'historical_sources_preserved_before_production_changes':{name:str(path) for name,path in archived.items()},
        'policy_call_median_seconds_excludes_load':sorted(row['seconds'] for row in experimental['policy_queries'])[len(experimental['policy_queries'])//2],
        'unresolved':['One known observation still exceeds componentwise tolerance against original CPU default/Flash backend; CPU Math reference passes there',
            'CPU default vs CPU Math changes task outcome on scene53; original CPU success is numerically fragile',
            'No new final-scene generalization evaluation after this repair',
            'No full matched-setting CPU-versus-NPU training reproduction',
            'Accurate policy is slower than the previous accelerated conditioner',
            'Existing Sites repository credential endpoint returns project_not_found; new history tab is prepared locally,not yet publicly deployed'],
        'global_porting_goal_complete':False,
        'evidence_sha256':{name:hashlib.file_digest((root/name).open('rb'),'sha256').hexdigest() for name in reports}}
    (root/'repair_closeout.json').write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
