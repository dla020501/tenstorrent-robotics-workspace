import copy
from pathlib import Path
import pytest
from tt_isaac.storage import ROOT
from tt_isaac import mujoco_batch_collision_status as module
from tt_isaac.mujoco_batch_collision_runtime_v2 import route
BASE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive'


def test_supported_collision_is_not_complete_batched_physics():
    s=module.status(BASE)
    assert s['collision_verified'] and s['boundary_guards_verified']
    assert (s['environments'],s['contact_slots'],s['contacts'])==(732,12495,6336)
    assert s['boundary_cases']==7 and s['active_groups_seen']==34 and len(s['failed_attempts'])==2
    assert not s['complete_batched_physics_verified'] and not s['cpu_speedup_verified']


@pytest.mark.parametrize('change',['missing-row','slots','c-audit','source','boundary-source','inactive','unsupported'])
def test_incomplete_or_changed_evidence_rejected(monkeypatch,change):
    original=module.read_json
    def altered(path,*args):
        a=copy.deepcopy(original(path,*args))
        if Path(path)==BASE/'batch-collision-v1/audit.json':
            if change=='missing-row':a['records'].pop()
            if change=='slots':a['contact_slots']=7757
            if change=='c-audit':a['independent_original_c_verified']=False
            if change=='source':a['sources_sha256'][str(BASE/'batch-collision-v1/native-v2.json')]='bad'
        if Path(path)==BASE/'batch-collision-v1/boundaries-v2.json':
            if change=='boundary-source':a['sources_sha256'][str(BASE/'batch-collision-v1/audit.json')]='bad'
            if change=='inactive':a['inactive_error_isolated']=False
            if change=='unsupported':a['unsupported_group_rejected_before_narrowphase']=False
        return a
    monkeypatch.setattr(module,'read_json',altered);s=module.status(BASE)
    assert not (s['collision_verified'] and s['boundary_guards_verified'])


def test_any_environment_with_missing_active_provider_is_rejected():
    groups=[{'id':'g0'},{'id':'g1'}]
    assert route([1,0,0,0],2,groups,{'g0'})==[0]
    with pytest.raises(ValueError,match='Unsupported active'):route([1,0,0,1],2,groups,{'g0'})
    for flags in ([1,0],[1,0,2,0]):
        with pytest.raises(ValueError,match='binary'):route(flags,2,groups,{'g0'})
