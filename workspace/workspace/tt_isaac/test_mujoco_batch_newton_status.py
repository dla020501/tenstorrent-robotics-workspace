from pathlib import Path
import copy
import pytest
from tt_isaac.storage import ROOT
from tt_isaac import mujoco_batch_newton_status as module
BASE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive'


def test_independent_stopping_is_not_complete_batched_physics():
    s=module.status(BASE)
    assert s['direction_verified'] and s['physical_direction_solves']==320 and s['direction_batch_sizes']==[4,16]
    assert s['newton_verified'] and s['newton_environments']==36 and s['freeze_checks']==42 and s['previous_error']
    assert not s['complete_batched_physics_verified'] and not s['cpu_speedup_verified']


@pytest.mark.parametrize('change',['freeze','budget','missing-batch','duplicate-case','direction-isolation','direction-recovery','source'])
def test_incomplete_or_changed_solver_evidence_rejected(monkeypatch,change):
    original=module.read_json
    def altered(path,*args):
        v=copy.deepcopy(original(path,*args))
        if Path(path)==BASE/'batch-newton-v1/audit.json':
            if change=='freeze':v['converged_lane_freeze_checks']=0
            if change=='budget':v['original_c_budget_preserved']=False
            if change=='missing-batch':v['batches'].pop()
            if change=='duplicate-case':v['batches'][-1]['cases']=[0,0,0,0]
            if change=='source':v['sources_sha256'][str(BASE/'batch-newton-v1/native-v2.json')]='bad'
        if Path(path)==BASE/'batch-newton-direction-v1/audit.json':
            if change=='direction-isolation':v['failure_isolation_verified']=False
            if change=='direction-recovery':v['recovery_verified']=False
        return v
    monkeypatch.setattr(module,'read_json',altered)
    assert not module.status(BASE)['newton_verified']
