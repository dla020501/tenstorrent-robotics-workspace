from pathlib import Path
import copy
import pytest
from tt_isaac.storage import ROOT
from tt_isaac import mujoco_batch_fallback_status as module
BASE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive'


def test_mixed_fallback_scope_and_original_vs_synthetic_evidence():
    s=module.status(BASE)
    assert s['full_fallback_verified'] and s['environments']==24 and s['unaffected_lane_checks']==11
    assert s['original_fixture_environments']==22 and s['synthetic_overflow_environments']==2 and s['actual_overflow_counts']==[65,80]
    assert len(s['failed_attempts'])==2 and not s['complete_batched_physics_verified'] and not s['cpu_speedup_verified']


@pytest.mark.parametrize('change',['missing','route','overflow','unchanged','budget','source','synthetic'])
def test_incomplete_or_changed_fallback_evidence_rejected(monkeypatch,change):
    original=module.read_json
    def altered(path,*args):
        v=copy.deepcopy(original(path,*args))
        if Path(path)==BASE/'batch-fallback-v1/audit.json':
            if change=='missing':v['scenarios'].pop()
            if change=='route':v['scenarios'][-1]['full_mask']=[1,1,1,1]
            if change=='overflow':v['actual_overflow_counts']=[64,64]
            if change=='unchanged':v['unaffected_lane_checks']=0
            if change=='budget':v['original_fixture_c_budget_preserved']=False
            if change=='source':v['sources_sha256'][str(BASE/'batch-fallback-v1/native-v3.json')]='bad'
            if change=='synthetic':v['synthetic_overflow_environments']=0
        return v
    monkeypatch.setattr(module,'read_json',altered);assert not module.status(BASE)['full_fallback_verified']
