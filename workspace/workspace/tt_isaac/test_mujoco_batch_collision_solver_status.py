import copy
from pathlib import Path
import pytest
from tt_isaac.storage import ROOT
from tt_isaac import mujoco_batch_collision_solver_status as module
BASE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive'


def test_actual_collision_solver_is_not_complete_dynamics():
    s=module.status(BASE)
    assert s['collision_solver_verified'] and s['environments']==28 and s['distinct_states']==18
    assert s['constraint_rows']==37521 and s['full_solves']==5 and s['unaffected_lane_checks']==3
    assert not s['complete_batched_physics_verified'] and not s['cpu_speedup_verified']


@pytest.mark.parametrize('change',['missing-row','slots','c-audit','solver','budget','source','isolation'])
def test_incomplete_or_changed_evidence_rejected(monkeypatch,change):
    original=module.read_json
    def altered(path,*args):
        a=copy.deepcopy(original(path,*args))
        if Path(path)==BASE/'batch-collision-solver-v1/audit.json':
            if change=='missing-row':a['scenarios'].pop()
            if change=='slots':a['contact_slots']=7757
            if change=='c-audit':a['independent_original_c_contacts_verified']=False
            if change=='solver':a['independent_full_solver_verified']=False
            if change=='budget':a['original_c_budget_preserved']=False
            if change=='source':a['sources_sha256'][str(BASE/'batch-collision-solver-v1/native.json')]='bad'
            if change=='isolation':a['unaffected_lane_checks']=0
        return a
    monkeypatch.setattr(module,'read_json',altered)
    assert not module.status(BASE)['collision_solver_verified']
