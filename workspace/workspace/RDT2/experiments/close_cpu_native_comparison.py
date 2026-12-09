"""Close out the direct CPU controls and CPU-initialized native training study."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def main():
    root = Path('/data/s2/minseok/rdt2-assets/evidence')
    paths = {
        'cpu_controls': root / 'direct_cpu_training_controls_20261108.json',
        'cpu1000_paired': root / 'cpu_reactive_teacher_20261108/cpu_step1000_paired_final_rollouts.json',
        'transfer': root / 'native_cpu_weights_20261108/native_rollouts.json',
        'cpu_fp32': root / 'native_cpu_weights_20261108/cpu_fp32_scene53.json',
        'physics_replay': root / 'native_cpu_weights_20261108/precision_action_replay.json',
        'native_training': root / 'native_cpu_initialized_20261108/sim_training.json',
        'native_checkpoint_audit': root / 'native_cpu_initialized_20261108/checkpoint_audit.json',
        'native_before': root / 'native_cpu_initialized_20261108/rollouts_before.json',
        'native_after': root / 'native_cpu_initialized_20261108/rollouts_after200.json',
        'cpu_on_native_inputs': root / 'native_cpu_initialized_20261108/cpu_numeric_on_native_trajectories.json',
        'preprocessing': root / 'native_cpu_initialized_20261108/trajectory_preprocessing_comparison.json',
        'paper_cpu_series': root / 'paper_cpu_20261108/cpu_series_closeout.json'}
    data = {name: json.loads(path.read_text()) for name, path in paths.items()}
    for name, item in data.items():
        assert item.get('passed') if name == 'native_checkpoint_audit' else item['completed'], name
        history = item.get('historical_source_snapshot_for_completed_execution', {})
        for source, digest in item.get('source_sha256', {}).items():
            actual = Path(history.get(str(Path(source).resolve()), source))
            assert hashlib.file_digest(actual.open('rb'), 'sha256').hexdigest() == digest, (name, source)
    assert len(data['cpu1000_paired']['episodes']) == 5
    assert data['native_training']['completed_steps'] == 200 and data['native_training']['consumed_samples'] == 400
    assert len(data['native_before']['episodes']) == len(data['native_after']['episodes']) == 5
    same_seeds = [row['seed'] for row in data['native_before']['episodes']] == [row['seed'] for row in data['native_after']['episodes']]
    assert same_seeds and data['native_before']['noise_bank_sha256'] == data['native_after']['noise_bank_sha256']
    summaries = {}
    for name in ['cpu1000_paired', 'cpu_fp32', 'native_before', 'native_after']:
        rows = data[name]['episodes']
        summaries[name] = {'trials': len(rows), 'seeds': [row['seed'] for row in rows],
            'successes': sum(row['success'] for row in rows), 'stable_successes': sum(row['stable_success'] for row in rows),
            'maximum_lift_m': max(row['max_lift_m'] for row in rows)}
    transfer = data['transfer']; pairs = transfer['comparisons']; late_pairs = data['cpu_on_native_inputs']['records']
    output = {'completed': True, 'scope': __doc__, 'updated_utc': datetime.now(timezone.utc).isoformat(),
        'direct_cpu_training': data['cpu_controls']['experiments'], 'additional_rollout_summaries': summaries,
        'cpu250_native_transfer': transfer['summary'],
        'cpu250_native_numeric': {'cases': len(pairs),
            'maximum_normalized_nrmse_vs_cpu_fp32': max(row['vs_cpu_fp32_normalized_nrmse'] for row in pairs),
            'maximum_normalized_nrmse_vs_cpu_bf16': max(row['vs_cpu_bf16_normalized_nrmse'] for row in pairs)},
        'native_training': {'cpu_initialization_updates': 250, 'actual_npu_updates': 200,
            'native_frame_exposures_including_repeats': 400, 'checkpoint_audit_passed': data['native_checkpoint_audit']['passed'],
            'distinct_frames_used': data['native_checkpoint_audit']['distinct_frames_actually_used_in_updates'],
            'all250_active_gradients_initialized_each_microbatch': True,
            'changed_active_tensors': data['native_checkpoint_audit']['changed_active_tensors'],
            'paired_seeds_and_noise_identical': True},
        'cpu_numeric_on_native_trajectories': {'cases': len(late_pairs),
            'maximum_normalized_nrmse': max(row['normalized_nrmse'] for row in late_pairs),
            'maximum_tcp_target_position_rmse_m': max(row['tcp_target_position_rmse_m'] for row in late_pairs),
            'all_existing_gates_passed': data['cpu_on_native_inputs']['all_existing_numeric_gates_passed'],
            'all_processor_inputs_bitwise_equal': data['preprocessing']['all_inputs_bitwise_equal']},
        'rdt1b_cpu': data['paper_cpu_series']['rdt1b_summary'],
        'important_limits': ['No paper50K-update physical robot training reproduction',
            'NPU200 is warm-started from CPU250, not trained from public initialization',
            'CPU/NPU training batch sizes differ; not a matched optimizer comparison',
            'Paired re-evaluations are not additional independent test scenes',
            'Small action error is not proof of task-outcome equivalence',
            'Controller-target versus measured-future-trajectory labeling remains an untested data-semantics hypothesis',
            'No physical robot test; no SDK changes in this continuation'],
        'global_porting_goal_complete': False,
        'source_reports': {name: {'path': str(path), 'sha256': hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()} for name, path in paths.items()},
        'site': 'https://rdt2-porting-status-20261108.refreshingknoll1.chatgpt.site/reactive-cpu.html'}
    (root / 'cpu_native_comparison_closeout_20261108.json').write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    main()
