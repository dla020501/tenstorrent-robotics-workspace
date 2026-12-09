import copy
from pathlib import Path
import pytest
from tt_isaac.storage import ROOT
from tt_isaac import mujoco_batch_legacy_status as module
BASE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive'


def test_complete_box_capacity_does_not_imply_complete_simulator():
    s=module.status(BASE)
    assert s['contacts_verified'] and s['groups']==7 and s['batch_sizes']==[4,16]
    assert (s['environments'],s['pair_cases'],s['contacts'])==(456,26192,14489)
    assert [r['actual'] for r in s['capacity_witnesses']]==[8,9,8,9]
    assert not s['complete_batched_physics_verified'] and not s['cpu_speedup_verified']


@pytest.mark.parametrize('change',['missing-row','duplicate-case','capacity','count','audit','source','row'])
def test_incomplete_or_changed_evidence_rejected(monkeypatch,change):
    original=module.read_json
    def altered(path,*args):
        a=copy.deepcopy(original(path,*args))
        if Path(path)==BASE/'batch-legacy-v1/audit.json':
            if change=='missing-row':a['records'].pop()
            if change=='duplicate-case':a['records'][0]['cases']=[0,0,0,0]
            if change=='capacity':a['capacity_witnesses'][0]['actual']=4
            if change=='count':a['contacts']=0
            if change=='audit':a['independent_original_c_verified']=False
            if change=='source':a['sources_sha256'][str(BASE/'batch-legacy-v1/native.json')]='bad'
            if change=='row':a['records'][0]['independent_original_c_verified']=False
        return a
    monkeypatch.setattr(module,'read_json',altered)
    assert not module.status(BASE)['contacts_verified']
