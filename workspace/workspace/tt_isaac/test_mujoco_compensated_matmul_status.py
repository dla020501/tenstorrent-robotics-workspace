import copy
from pathlib import Path
import pytest
from tt_isaac.storage import ROOT
from tt_isaac import mujoco_compensated_matmul_status as module
BASE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive'


def test_isolated_products_do_not_approve_physics():
    s=module.status(BASE)
    assert s['evidence_verified'] and s['product_cases']==36 and s['environment_products']==144
    assert s['error_regression_cases']==36 and s['maximum_scaled_error']['compensated']>s['maximum_scaled_error']['pairwise_fp32']
    assert not s['physics_verified'] and not s['physics_integration_approved'] and not s['cpu_speedup_verified']


@pytest.mark.parametrize('change',['source','case','error','regressions','physics','approved','speedup'])
def test_invalid_evidence_not_promoted(monkeypatch,change):
    original=module.read_json
    def altered(path,*args):
        a=copy.deepcopy(original(path,*args))
        if Path(path)==BASE/'compensated-matmul-v1/audit.json':
            if change=='source':a['sources_sha256'][str(BASE/'compensated-matmul-v1/native.json')]='bad'
            if change=='case':a['records'].pop()
            if change=='error':a['maximum_scaled_error']['compensated']=0.
            if change=='regressions':a['error_regression_cases']=0
            if change=='physics':a['physics_verified']=True
            if change=='approved':a['physics_integration_approved']=True
            if change=='speedup':a['cpu_speedup_verified']=True
        return a
    monkeypatch.setattr(module,'read_json',altered)
    assert not module.status(BASE)['evidence_verified']
