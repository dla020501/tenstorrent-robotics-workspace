import copy
from pathlib import Path
import pytest
from tt_isaac.storage import ROOT
from tt_isaac import mujoco_batch_sphere_status as module
BASE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive'


def test_original_analytic_contacts_are_component_only():
    s=module.status(BASE)
    assert s['contacts_verified'] and s['groups']==['g5','g19'] and s['batch_sizes']==[4,16]
    assert (s['environments'],s['pair_cases'],s['contacts'],s['boundary_environments'])==(1784,133800,6680,48)
    assert not s['complete_batched_physics_verified'] and not s['cpu_speedup_verified']


@pytest.mark.parametrize('change',['missing-row','duplicate-case','boundary','count','audit','source','row'])
def test_missing_or_changed_evidence_rejected(monkeypatch,change):
    original=module.read_json
    def altered(path,*args):
        a=copy.deepcopy(original(path,*args))
        if Path(path)==BASE/'batch-sphere-v1/audit.json':
            if change=='missing-row':a['records'].pop()
            if change=='duplicate-case':a['records'][0]['cases']=[0,0,0,0]
            if change=='boundary':a['boundary_environments']=0
            if change=='count':a['contacts']=0
            if change=='audit':a['independent_original_c_verified']=False
            if change=='source':a['sources_sha256'][str(BASE/'batch-sphere-v1/native.json')]='bad'
            if change=='row':a['records'][0]['independent_original_c_verified']=False
        return a
    monkeypatch.setattr(module,'read_json',altered)
    assert not module.status(BASE)['contacts_verified']
