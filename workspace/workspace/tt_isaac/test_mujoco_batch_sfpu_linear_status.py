from tt_isaac.storage import ROOT
from tt_isaac import mujoco_batch_sfpu_linear_status as module


def test_failed_continuous_candidate_does_not_claim_measurement_or_physics():
    s=module.status(ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive')
    assert s['component_verified'] and not s['trajectory_verified'] and not s['measurement_verified']
    assert not s['cpu_speedup_verified'] and not s['complete_batched_physics_verified']
    assert 'bounds exceeded' in s['previous_sfpu_failure']
