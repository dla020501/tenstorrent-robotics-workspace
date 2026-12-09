from pathlib import Path
import copy
import pytest
from tt_isaac.storage import ROOT
from tt_isaac import mujoco_batch_physics_status as module

BASE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive'


def test_components_never_imply_complete_batched_physics_or_speedup():
    s=module.status(BASE)
    assert s['contact_packing_verified'] and s['contact_batch_sizes']==[4,16] and s['contact_environments']==184
    assert s['constraint_pipeline_verified'] and s['constraint_environments']==36
    assert not s['complete_batched_physics_verified'] and not s['cpu_speedup_verified'] and not s['task_success']
    assert len(s['remaining'])==5 and s['prior_cpu_attempt_error']


@pytest.mark.parametrize('change',['missing-environment','duplicate-cases','missing-batch','isolation','auditor','source-hash','full-rows'])
def test_partial_or_changed_batch_evidence_is_rejected(monkeypatch,change):
    original=module.read_json
    def altered(path,*args):
        v=copy.deepcopy(original(path,*args))
        if Path(path)==BASE/'batch-constraints-v2/audit.json':
            if change=='missing-environment':v['environments']=32
            if change=='duplicate-cases':v['batches'][-1]['cases']=[0,0,0,0]
            if change=='missing-batch':v['batches'].pop()
            if change=='auditor':v['sources_sha256'][str(ROOT/'tt_isaac/mujoco_batch_constraints_audit.py')]='bad'
            if change=='source-hash':v['sources_sha256'][str(BASE/'batch-constraints-v2/native.json')]='bad'
            if change=='full-rows':v['original_full_constraint_rows_verified']=False
        if Path(path)==BASE/'batch-contacts-v1/audit.json' and change=='isolation':v['independent_environment_isolation_verified']=False
        return v
    monkeypatch.setattr(module,'read_json',altered)
    s=module.status(BASE);assert not s['constraint_pipeline_verified']
    assert not s['complete_batched_physics_verified'] and not s['cpu_speedup_verified']
