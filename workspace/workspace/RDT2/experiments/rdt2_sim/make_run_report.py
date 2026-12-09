"""Consolidate completed training, numerical audits and robot task measurements."""
import hashlib
import json
import subprocess
from datetime import datetime,timezone
from pathlib import Path


def main():
    root=Path('/data/s2/minseok/rdt2-assets/evidence/three_hour_20261108')
    training_paths={'real20':'training.json','sim300':'sim_training.json',
        'sim700_extension':'sim_low_lr_extension/sim_training.json','short_yaw1000':'short_yaw_run/sim_training.json'}
    training={};total_updates=0
    for name,path in training_paths.items():
        data=json.loads((root/path).read_text());assert data.get('passed',data.get('completed',False))
        rows=data['steps' if name=='real20' else 'updates'];total_updates+=len(rows)
        training[name]={'updates_executed':len(rows),'run_config':data['run_config'],
            'mean_update_seconds':sum(row['seconds'] for row in rows)/len(rows) if name!='real20' else sum(data['training_seconds'])/len(rows),
            'weights':data['trained_weights'],'scope':'full frozen-conditioner recomputation per microbatch' if name=='real20' else 'FM updates using NPU-computed frozen feature caches'}
    assert total_updates==2020
    names=['pretrained','pretrained_matrix_core','cpu_pretrained','real_finetuned_matrix_core','cpu_real_finetuned',
        'sim_finetuned_matrix_core','cpu_sim_finetuned','sim_finetuned_low_lr_matrix_core','cpu_sim_finetuned_low_lr',
        'sim_finetuned_short_yaw_matrix_core','cpu_sim_finetuned_short_yaw','sim_finetuned_short_yaw_final_matrix_core']
    phases={};native_episodes=cpu_episodes=0
    for name in names:
        data=json.loads((root/(name+'.json')).read_text());assert data['completed']
        assert [row['seed'] for row in data['episodes']]==data['seeds']
        assert sum(row['policy_queries'] for row in data['episodes'])==len(data['policy_queries'])
        assert all(row['steps']==600 or row['stable_success'] for row in data['episodes'])
        if name.startswith('cpu_'):cpu_episodes+=len(data['episodes']);assert data['cpu_process_npu_access_denied']
        else:native_episodes+=len(data['episodes']);assert data['all_declared_sources_unchanged']
        phases[name]={k:data[k] for k in ['seeds','successes','stable_successes','latency_median_seconds']}
        phases[name]['maximum_height_m']=max(row['max_lift_m'] for row in data['episodes'])
        phases[name]['both_grasp_control_frames']=sum(row['both_grasp_steps'] for row in data['episodes'])
        phases[name]['arm_control_saturation_fraction']=sum(row['clipped_controller_arm_steps'] for row in data['episodes'])/(2*sum(row['steps'] for row in data['episodes']))
    pairs=json.loads((root/'rollout_pair_audit.json').read_text());assert pairs['passed'] and pairs['all_requested_pairs_complete'] and len(pairs['pairs'])==18
    final_numerics=json.loads((root/'final_numerics_audit.json').read_text());assert final_numerics['passed']
    late_numerics=json.loads((root/'late_cpu_numerics_audit.json').read_text());assert late_numerics['passed']
    assert len(late_numerics['cases'])==5 and late_numerics['cpu_process_npu_access_denied']
    assert not late_numerics['model_or_physics_adjustments_performed']
    assert late_numerics['trained_weights']==training['short_yaw1000']['weights']
    final=phases['sim_finetuned_short_yaw_final_matrix_core']
    sdk=Path('/workspace/repos/tt-metal');site=Path('/workspace/sites/rdt2-porting-status-20261108')
    manifest=json.loads((site/'dist/code/manifest.json').read_text())
    changed=subprocess.check_output(['git','diff','--name-only'],cwd=sdk,text=True).splitlines()
    assert len(changed)==13 and set(changed)=={r['path'] for r in manifest['working_tree_diff_files']}
    assert all(hashlib.sha256((sdk/row['path']).read_text().encode()).hexdigest()==row['after_sha256'] for row in manifest['working_tree_diff_files'])
    report={'measurement_complete':True,'global_porting_goal_complete':False,'updated_utc':datetime.now(timezone.utc).isoformat(),
        'this_experiment_series_started_utc':'2026-11-08T07:11:31Z','native_successful_updates_executed':total_updates,
        'discarded_oom_run_updates':1,'training':training,'native_learned_policy_episodes':native_episodes,
        'cpu_learned_policy_episodes':cpu_episodes,'phases':phases,'final_test':final,
        'final_model_selected_before_test':True,'final_test_registration':json.loads((root/'final_test_registration.json').read_text()),
        'initial_action_comparisons':len(pairs['pairs'])+len(final_numerics['cases']),
        'maximum_initial_action_relative_l2_error':max(max(r['first_chunk_normalized_nrmse'] for r in pairs['pairs']),final_numerics['maximum_normalized_nrmse']),
        'maximum_case_initial_tcp_target_rmse_m':max(max(r['first_chunk_world_tcp_target_position_rmse_m'] for r in pairs['pairs']),final_numerics['maximum_case_world_tcp_target_position_rmse_m']),
        'late_action_comparisons':len(late_numerics['cases']),
        'maximum_late_action_relative_l2_error':max(r['normalized_nrmse'] for r in late_numerics['cases']),
        'maximum_case_late_tcp_target_rmse_m':max(r['world_tcp_target_position_rmse_m'] for r in late_numerics['cases']),
        'numerical_scope':'23 initial chunks and5 last recorded chunks on identical RGB/zero-state/noise. Late CPU comparisons shadow already executed NPU queries without physics rerun; not full-trajectory numerical identity',
        'cpu_final_five_full_rollouts_performed':False,'cpu_final_five_initial_actions_performed':True,
        'pci_device':5,'resets_by_this_run':0,'tt_metal_accumulated_diff_files':13,'tt_metal_diff_unchanged_during_this_series':True,
        'limitations':['TwoArmLift simulation only; no physical robot task test','Repeated3-seed development evaluations plus preregistered5-seed final test',
            'FM expert250active tensors trained; conditioner729tensors frozen in this series','Cached FM update times exclude frozen-feature cache generation',
            'Whole-conditioner training megakernel and general production convergence remain open'],
        'result':'No stable robot-task success obtained' if final['stable_successes']==0 else 'Bounded simulated task successes observed; wider qualification remains open'}
    (root/'run_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['measurement_complete','native_successful_updates_executed','native_learned_policy_episodes','cpu_learned_policy_episodes','final_test','initial_action_comparisons','maximum_initial_action_relative_l2_error','maximum_case_initial_tcp_target_rmse_m','result']},indent=2),flush=True)


if __name__=='__main__':main()
