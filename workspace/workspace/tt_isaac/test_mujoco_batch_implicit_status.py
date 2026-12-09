import copy
from pathlib import Path
import pytest
from tt_isaac.storage import ROOT
from tt_isaac import mujoco_batch_implicit_status as module
BASE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive'


def test_implicit_handoff_does_not_claim_complete_physics():
    s=module.status(BASE)
    assert s['implicit_verified'] and s['state_handoff_verified']
    assert s['environments']==188 and s['handoff_environments']==184
    assert s['invalid_cases']==10 and s['isolation_recovery_checks']==110
    assert not s['complete_batched_physics_verified'] and not s['cpu_speedup_verified']


@pytest.mark.parametrize('change',['missing-row','invalid','c-audit','source','handoff-source','handoff-row','handoff-c'])
def test_incomplete_or_changed_evidence_rejected(monkeypatch,change):
    original=module.read_json
    def altered(path,*args):
        a=copy.deepcopy(original(path,*args))
        if Path(path)==BASE/'batch-implicit-v1/audit.json':
            if change=='missing-row':a['records'].pop()
            if change=='invalid':a['invalid_cases']=0
            if change=='c-audit':a['independent_original_c_verified']=False
            if change=='source':a['sources_sha256'][str(BASE/'batch-implicit-v1/native.json')]='bad'
        if Path(path)==BASE/'batch-implicit-v1/handoff-audit.json':
            if change=='handoff-source':a['sources_sha256'][str(BASE/'batch-implicit-v1/handoff.json')]='bad'
            if change=='handoff-row':a['records'].pop()
            if change=='handoff-c':a['independent_original_c_verified']=False
        return a
    monkeypatch.setattr(module,'read_json',altered)
    assert not module.status(BASE)['state_handoff_verified']
