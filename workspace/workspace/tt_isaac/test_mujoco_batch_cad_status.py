import copy
from pathlib import Path
import pytest
from tt_isaac.storage import ROOT
from tt_isaac import mujoco_batch_cad_status as module
BASE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive'


def test_cad_pair_proof_does_not_claim_full_physics():
    s=module.status(BASE)
    assert s['cad_contacts_verified'] and s['groups']==37 and s['batch_sizes']==[4,16]
    assert (s['environments'],s['pair_cases'],s['contacts'])==(2200,57172,677)
    assert not s['complete_batched_physics_verified'] and not s['cpu_speedup_verified']


@pytest.mark.parametrize('change',['missing-row','duplicate-environment','contacts','group-count','audit','source','row'])
def test_missing_or_changed_evidence_is_rejected(monkeypatch,change):
    original=module.read_json
    def altered(path,*args):
        a=copy.deepcopy(original(path,*args))
        if Path(path)==BASE/'batch-cad-v1/audit.json':
            if change=='missing-row':a['records'].pop()
            if change=='duplicate-environment':a['records'][0]['cases']=[0,0,0,0]
            if change=='contacts':a['contacts']=0
            if change=='group-count':a['groups']=36
            if change=='audit':a['independent_original_c_verified']=False
            if change=='source':a['sources_sha256'][str(BASE/'batch-cad-v1/native.json')]='bad'
            if change=='row':a['records'][0]['independent_original_c_verified']=False
        return a
    monkeypatch.setattr(module,'read_json',altered)
    assert not module.status(BASE)['cad_contacts_verified']
