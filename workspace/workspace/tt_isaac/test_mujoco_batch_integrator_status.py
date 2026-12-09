import copy
from pathlib import Path
import pytest
from tt_isaac.storage import ROOT
from tt_isaac import mujoco_batch_integrator_status as module
BASE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive'


def test_integration_state_handoff_does_not_claim_full_simulator():
    s=module.status(BASE)
    assert s['integration_kinematics_verified'] and s['environments']==1464 and s['batch_sizes']==[4,16]
    assert s['persistent_steps_per_batch']==64 and s['unreset_environment_checks']==20
    assert not s['complete_batched_physics_verified'] and not s['cpu_speedup_verified']


@pytest.mark.parametrize('change',['missing-step','count','reset','handoff','c-audit','source','row'])
def test_evidence_tampering_is_rejected(monkeypatch,change):
    original=module.read_json
    def altered(path,*args):
        a=copy.deepcopy(original(path,*args))
        if Path(path)==BASE/'batch-integrator-v1/audit.json':
            if change=='missing-step':a['records'].pop()
            if change=='count':a['persistent_environments']=1264
            if change=='reset':a['unreset_environment_checks']=0
            if change=='handoff':a['direct_state_handoff_verified']=False
            if change=='c-audit':a['independent_original_c_verified']=False
            if change=='source':a['sources_sha256'][str(BASE/'batch-integrator-v1/native.json')]='bad'
            if change=='row':a['records'][0]['independent_c_verified']=False
        return a
    monkeypatch.setattr(module,'read_json',altered)
    assert not module.status(BASE)['integration_kinematics_verified']
