import copy
from pathlib import Path
import pytest
from tt_isaac.storage import ROOT
from tt_isaac import mujoco_batch_sfpu_search_status as module
BASE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive'


def test_bit_exact_fusion_does_not_claim_cpu_speedup():
    s=module.status(BASE)
    assert s['component_verified'] and s['component_environments']==36 and s['full_force_rows']==37521
    assert s['trajectory_verified'] and s['original_routing_verified'] and s['steps']==64 and s['captured_programs']==10
    assert s['measurement_verified']
    assert not s['cpu_speedup_verified'] and not s['complete_batched_physics_verified']


@pytest.mark.parametrize('change',['component-exact','component-source','force-rows','trajectory-exact','trace-count','trace-source','trial','ratio','speedup','accuracy'])
def test_incomplete_or_changed_evidence_rejected(monkeypatch,change):
    original=module.read_json
    def altered(path,*args):
        a=copy.deepcopy(original(path,*args))
        if Path(path)==BASE/'batch-newton-sfpu-search-v1/audit.json':
            if change=='component-exact':a['original_c_budget_preserved']=False
            if change=='component-source':a['sources_sha256'][str(BASE/'batch-newton-sfpu-search-v1/native.json')]='bad'
            if change=='force-rows':a['device_full_force_restoration_verified']=False
        if Path(path)==BASE/'batch-world-v1/sfpu_search-proof.json':
            if change=='trajectory-exact':a['trace_schedule_verified']=False
            if change=='trace-count':a['trace_replays'][7]=0
            if change=='trace-source':a['sources_sha256'][str(BASE/'batch-world-v1/sfpu_search.json')]='bad'
        if Path(path)==BASE/'batch-world-sfpu-search-timing-v1/audit.json':
            if change=='ratio':a['cpu_speedup_ratio']=2.
            if change=='speedup':a['cpu_speedup_verified']=True
            if change=='accuracy':a['maximum_qvel_error']=.002
        if Path(path)==BASE/'batch-world-sfpu-search-timing-v1/native.json' and change=='trial':a['records'].pop()
        return a
    monkeypatch.setattr(module,'read_json',altered)
    assert not module.status(BASE)['measurement_verified']
