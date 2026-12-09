"""Independently audit the saved direct-CPU model and AdamW training state."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import torch


def main():
    torch.set_num_threads(4)
    assert not torch.cuda.is_available()
    root = Path('/data/s2/minseok/rdt2-assets/evidence/cpu_reactive_teacher_20261108')
    training = json.loads((root / 'training.json').read_text())
    registration = json.loads((root / 'registration.json').read_text())
    assert training['completed'] and training['actual_optimizer_updates'] == 1000
    assert [row['step'] for row in training['updates']] == list(range(1, 1001))
    assert all(row['learning_rate'] > 0 and row['gradient_norm_before_clip'] >= 0
               for row in training['updates'])
    assert [row['step'] for row in training['validation']] == [0, 250, 500, 750, 1000]
    assert training['best_step'] == min(training['validation'], key=lambda row: row['normalized_action_mse'])['step']
    for source, digest in registration['source_sha256'].items():
        assert hashlib.file_digest(Path(source).open('rb'), 'sha256').hexdigest() == digest
    checkpoint = torch.load(root / 'latest_training_checkpoint.pt', map_location='cpu', weights_only=True, mmap=True)
    assert checkpoint['step'] == 1000 and checkpoint['sampler']['consumed'] == 32000
    state = checkpoint['optimizer']['state']
    assert len(state) == 250
    assert all(float(value['step']) == 1000 for value in state.values())
    assert all(value[field].dtype == torch.float32 and torch.isfinite(value[field]).all()
               for value in state.values() for field in ['exp_avg', 'exp_avg_sq'])
    latest = torch.load(root / 'weights_step_001000.pt', map_location='cpu', weights_only=True, mmap=True)
    initial = torch.load(registration['initial_weights'], map_location='cpu', weights_only=True, mmap=True)
    assert len(latest) == len(initial) == len(checkpoint['model']) == 292
    inactive = set(training['first_backward']['inactive_parameter_names'])
    assert len(inactive) == 42
    changed = []
    for name, value in latest.items():
        assert value.device.type == 'cpu' and value.dtype == torch.float32 and torch.isfinite(value).all()
        assert torch.equal(value, checkpoint['model'][name]), name
        if name in inactive:
            assert torch.equal(value, initial[name].float()), name
        if not torch.equal(value, initial[name].float()):
            changed.append({'name': name, 'max_abs_change': float((value - initial[name].float()).abs().max())})
    assert changed
    assert training['first_backward']['all_active_gradients_finite']
    assert training['first_backward']['maximum_actual_parameter_update'] > 0
    report = {'passed': True, 'scope': __doc__, 'finished_utc': datetime.now(timezone.utc).isoformat(),
              'cpu_process_npu_access_denied': True, 'npu_executions': 0, 'cuda_executions': 0,
              'actual_cpu_optimizer_updates': 1000, 'accumulated_frame_exposures_including_repeats': 32000,
              'unique_training_frames': sum(shard['samples'] for shard in registration['datasets']['train']['shards']), 'active_adamw_states': len(state),
              'all_adamw_moments_finite_fp32_and_step1000': True,
              'all292_latest_export_tensors_equal_training_checkpoint': True,
              'all42_unused_tensors_unchanged_from_public_initialization': True,
              'changed_model_tensors': len(changed), 'parameter_changes': changed,
              'best_validation_step': training['best_step'],
              'latest_checkpoint_sha256': hashlib.file_digest((root / 'latest_training_checkpoint.pt').open('rb'), 'sha256').hexdigest(),
              'feature_cache_sha256': hashlib.file_digest((root / 'corrected_cpu_features.pt').open('rb'), 'sha256').hexdigest()}
    (root / 'training_checkpoint_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'parameter_changes'}, indent=2))


if __name__ == '__main__':
    main()
