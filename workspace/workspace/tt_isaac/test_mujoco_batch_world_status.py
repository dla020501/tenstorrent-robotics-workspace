import copy
from pathlib import Path
import pytest
from tt_isaac.storage import ROOT
from tt_isaac import mujoco_batch_world_status as module
BASE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive'


def test_state_derived_steps_are_distinct_from_throughput():
    s=module.status(BASE)
    assert s['snapshot_physics_verified'] and s['snapshot_environments']==72 and s['original_states']==18
    assert s['applied_force_variants']==4 and len(s['failed_intermediate_attempts'])==2
    assert s['maximum_snapshot_qpos_error']<1e-4 and s['maximum_snapshot_qvel_error']<1e-3
    assert not s['complete_batched_physics_verified'] and not s['cpu_speedup_verified']


@pytest.mark.parametrize('change',['missing-row','states','c-audit','source','velocity','position','case-order'])
def test_incomplete_or_changed_snapshot_rejected(monkeypatch,change):
    original=module.read_json
    def altered(path,*args):
        a=copy.deepcopy(original(path,*args))
        if Path(path)==BASE/'batch-world-v1/audit.json':
            if change=='missing-row':a['records'].pop()
            if change=='states':a['original_states']=1
            if change=='c-audit':a['independent_original_c_verified']=False
            if change=='source':a['sources_sha256'][str(BASE/'batch-world-v1/native.json')]='bad'
            if change=='velocity':a['records'][0]['errors'][0]['qvel']=.002
            if change=='position':a['records'][0]['errors'][0]['qpos']=.0002
            if change=='case-order':a['records'][0]['cases'].reverse()
        return a
    monkeypatch.setattr(module,'read_json',altered)
    assert not module.status(BASE)['snapshot_physics_verified']


def test_continuous_evidence_keeps_previous_failure_and_no_speed_claim():
    s=module.status(BASE)
    assert s['continuous_physics_verified'] and s['continuous_steps']==64 and s['continuous_environments']==256
    assert 'g92' in s['previous_continuous_failure'] and s['maximum_continuous_qvel_error']<1e-3
    assert not s['complete_batched_physics_verified'] and not s['cpu_speedup_verified']


@pytest.mark.parametrize('change',['missing-step','switches','c-audit','source','velocity','position','missing-environment'])
def test_incomplete_or_changed_continuous_evidence_rejected(monkeypatch,change):
    original=module.read_json
    def altered(path,*args):
        a=copy.deepcopy(original(path,*args))
        if Path(path)==BASE/'batch-world-v1/continuous-v2-audit.json':
            if change=='missing-step':a['records'].pop()
            if change=='switches':a['forced_switch_steps']=[]
            if change=='c-audit':a['independent_original_c_verified']=False
            if change=='source':a['sources_sha256'][str(BASE/'batch-world-v1/continuous-v2.json')]='bad'
            if change=='velocity':a['records'][0]['errors'][0]['qvel']=.002
            if change=='position':a['records'][0]['errors'][0]['qpos']=.0002
            if change=='missing-environment':a['records'][0]['errors'].pop()
        return a
    monkeypatch.setattr(module,'read_json',altered)
    assert not module.status(BASE)['continuous_physics_verified']
