"""Audit the frozen-model lifetime fix against the preserved backward OOM run."""
import hashlib
import json
import math
from datetime import datetime,timezone
from pathlib import Path


def main():
    root=Path('/data/s2/minseok/rdt2-assets/evidence/three_hour_20261108')
    previous=json.loads((root/'sim_training_retained_conditioner_oom_failure/sim_training.json').read_text())
    current=json.loads((root/'sim_training.json').read_text())
    assert len(current['updates'])>=3 and current['frozen_conditioner_device_weights_released_after_cache']
    assert previous['heldout_before']==current['heldout_before']
    first_fields=['keys','loss','micro_losses','gradient_norm','learning_rate']
    assert all(previous['updates'][0][k]==current['updates'][0][k] for k in first_fields)
    assert previous['run_config']==current['run_config'] and previous['initialization']==current['initialization']
    assert previous['train_dataset_fingerprint']==current['train_dataset_fingerprint']
    assert previous['heldout_dataset_fingerprint']==current['heldout_dataset_fingerprint']
    changed=[p for p,h in previous['source_sha256'].items() if current['source_sha256'][p]!=h]
    assert changed==['experiments/rdt2_sim/train_sim_cached.py']
    assert all(math.isfinite(x) for row in current['updates'] for x in [row['loss'],row['gradient_norm'],*row['micro_losses']])
    report={'passed':True,'scope':__doc__,'audited_utc':datetime.now(timezone.utc).isoformat(),'npu_executions_in_this_audit':0,
        'failed_run_updates_completed':len(previous['updates']),'fixed_run_updates_completed':len(current['updates']),
        'fixed_run_terminal':current['completed'],'all24_initial_losses_and_physical_action_metrics_exact':True,
        'first_update_keys_losses_gradient_norm_learning_rate_exact':True,
        'dataset_hyperparameters_initial_weights_unchanged':True,'changed_declared_sources':changed,
        'all_completed_fixed_run_losses_and_gradient_norms_finite':True,
        'audit_source_sha256':hashlib.file_digest(Path(__file__).open('rb'),'sha256').hexdigest()}
    (root/'memory_release_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
