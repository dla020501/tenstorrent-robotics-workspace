"""Consolidate completed direct CPU training controls without pooling test sets."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def main():
    evidence = Path('/data/s2/minseok/rdt2-assets/evidence')
    report = {'completed': True, 'finished_utc': datetime.now(timezone.utc).isoformat(),
        'scope': __doc__, 'experiments': {}, 'npu_training_or_inference_executions': 0,
        'cuda_executions': 0, 'rdt2_task_success_demonstrated_in_these_cpu_tests': False,
        'interpretation': {
            'tested_cpu_training': 'Public original RDT2-FM expert was fine-tuned with CPU backward and AdamW, then actually evaluated in CPU physics',
            'not_only_npu_failure': 'CPU-trained policy failures mean observed task failure is not specific evidence of an NPU-only defect',
            'undertraining_not_ruled_out': 'Only 1000 updates per run and small custom simulation datasets; not the paper 50K-update real-robot fine-tune',
            'attribution_not_identified': 'Data quantity/semantics, frozen visual conditioning, optimization and simulation domain/controller differences remain confounded',
            'teacher_is_not_learned_policy': 'Privileged demonstration-controller success is not RDT2 neural-policy success',
            'global_porting_goal_complete': False}}
    for label, folder in [('timed_demonstrations', 'cpu_training_20261108'),
                          ('reactive_demonstrations', 'cpu_reactive_teacher_20261108')]:
        root = evidence / folder
        training = json.loads((root / 'training.json').read_text())
        registration = json.loads((root / 'registration.json').read_text())
        audit = json.loads((root / 'training_checkpoint_audit.json').read_text())
        rollout = json.loads((root / 'cpu_trained_rollouts.json').read_text())
        assert training['completed'] and training['actual_optimizer_updates'] == 1000
        assert audit['passed'] and audit['actual_cpu_optimizer_updates'] == 1000
        assert rollout['completed'] and rollout['cpu_process_npu_access_denied']
        assert rollout['all_declared_sources_unchanged']
        assert len(rollout['episodes']) == 9
        for source, digest in registration['source_sha256'].items():
            assert hashlib.file_digest(Path(source).open('rb'), 'sha256').hexdigest() == digest
        splits = {}
        for split in ['training_scene', 'development', 'final']:
            rows = [row for row in rollout['episodes'] if row['split'] == split]
            splits[split] = {'trials': len(rows), 'seeds': [row['seed'] for row in rows],
                'successes': sum(row['success'] for row in rows),
                'stable_successes': sum(row['stable_success'] for row in rows),
                'maximum_lift_m': max(row['max_lift_m'] for row in rows)}
        assert [splits[split]['trials'] for split in splits] == [1, 3, 5]
        item = {'training_updates': 1000, 'unique_train_frames': audit['unique_training_frames'],
            'frame_exposures_including_repeats': audit['accumulated_frame_exposures_including_repeats'],
            'validation': training['validation'], 'best_validation_step': training['best_step'],
            'actually_evaluated_selected_cpu_updates': rollout['actual_cpu_optimizer_updates_in_checkpoint'],
            'rollouts': splits, 'checkpoint_audit_passed': True,
            'source_reports': {name: {'path': str(root / name),
                'sha256': hashlib.file_digest((root / name).open('rb'), 'sha256').hexdigest()}
                for name in ['training.json', 'registration.json', 'training_checkpoint_audit.json', 'cpu_trained_rollouts.json']}}
        if rollout['actual_cpu_optimizer_updates_in_checkpoint'] != 1000:
            latest_path = root / 'cpu_trained_latest1000_rollout.json'
            latest = json.loads(latest_path.read_text())
            assert latest['completed'] and latest['actual_cpu_optimizer_updates_in_checkpoint'] == 1000
            assert len(latest['episodes']) == 1
            row = latest['episodes'][0]
            item['latest1000_training_scene_retest'] = {'seed': row['seed'], 'success': row['success'],
                'stable_success': row['stable_success'], 'maximum_lift_m': row['max_lift_m'],
                'source_report': str(latest_path)}
            if row['stable_success']:
                report['rdt2_task_success_demonstrated_in_these_cpu_tests'] = True
        if any(row['stable_success'] for row in rollout['episodes']):
            report['rdt2_task_success_demonstrated_in_these_cpu_tests'] = True
        report['experiments'][label] = item
    output = evidence / 'direct_cpu_training_controls_20261108.json'
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'experiments'}, indent=2))


if __name__ == '__main__':
    main()
