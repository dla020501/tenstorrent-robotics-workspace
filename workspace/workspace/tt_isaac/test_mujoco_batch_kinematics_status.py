import copy
from pathlib import Path
import pytest
from tt_isaac.storage import ROOT
from tt_isaac import mujoco_batch_kinematics_status as module

BASE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive'


def test_original_c_batch_evidence_is_component_only():
    s=module.status(BASE)
    assert s['kinematics_verified'] and s['environments']==308 and s['distinct_cases']==145
    assert s['batch_sizes']==[4,16] and s['maximum_raw_error']<1e-12
    assert s['prior_attempt_error']
    assert not s['complete_batched_physics_verified'] and not s['cpu_speedup_verified']


@pytest.mark.parametrize('change',['missing-batch','cases','count','c-audit','row-audit','auditor','source'])
def test_incomplete_or_changed_evidence_rejected(monkeypatch,change):
    original=module.read_json
    def changed(path,*args):
        a=copy.deepcopy(original(path,*args))
        if Path(path)==BASE/'batch-kinematics-v1/audit.json':
            if change=='missing-batch':a['batches'].pop()
            if change=='cases':a['batches'][0]['cases']=[0,0,0,0]
            if change=='count':a['environments']=304
            if change=='c-audit':a['independent_original_c_verified']=False
            if change=='row-audit':a['batches'][0]['independent_c_verified']=False
            if change=='auditor':a['sources_sha256'][str(ROOT/'tt_isaac/mujoco_batch_kinematics_audit.py')]='bad'
            if change=='source':a['sources_sha256'][str(BASE/'batch-kinematics-v1/native-v2.json')]='bad'
        return a
    monkeypatch.setattr(module,'read_json',changed)
    assert not module.status(BASE)['kinematics_verified']
