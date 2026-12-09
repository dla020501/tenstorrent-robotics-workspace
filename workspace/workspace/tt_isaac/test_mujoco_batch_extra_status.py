import copy
from pathlib import Path
import pytest
from tt_isaac.storage import ROOT
from tt_isaac import mujoco_batch_extra_status as module
BASE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive'


def test_five_providers_do_not_claim_full_physics_or_speed():
    s=module.status(BASE)
    assert s['contacts_verified'] and s['environments']==2660 and s['pair_cases']==73416
    assert s['groups']==['g32','g41','g42','g80','g92'] and s['contacts']==186
    assert not s['complete_batched_physics_verified'] and not s['cpu_speedup_verified']


@pytest.mark.parametrize('change',['missing-row','group','c-audit','source','contacts','witness','cases'])
def test_incomplete_or_changed_evidence_rejected(monkeypatch,change):
    original=module.read_json
    def altered(path,*args):
        a=copy.deepcopy(original(path,*args))
        if Path(path)==BASE/'batch-extra-contacts-v1/audit.json':
            if change=='missing-row':a['records'].pop()
            if change=='group':a['groups'].pop()
            if change=='c-audit':a['independent_original_c_verified']=False
            if change=='source':a['sources_sha256'][str(BASE/'batch-extra-contacts-v1/native.json')]='bad'
            if change=='contacts':a['contacts']=0
            if change=='witness':a['loaded_witnesses']=0
            if change=='cases':a['records'][0]['cases'].reverse()
        return a
    monkeypatch.setattr(module,'read_json',altered)
    assert not module.status(BASE)['contacts_verified']
