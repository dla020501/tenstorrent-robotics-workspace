import copy
from pathlib import Path
import pytest
from tt_isaac.storage import ROOT
from tt_isaac import mujoco_batch_broadphase_status as module
BASE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive'


def test_complete_candidates_are_not_complete_collision_or_physics():
    s=module.status(BASE)
    assert s['broadphase_verified'] and s['environments']==1312 and s['batch_sizes']==[4,16]
    assert s['kinematics_environments']==308 and s['invalid_inputs']==12 and s['trace_replays']==149
    assert not s['complete_batched_physics_verified'] and not s['cpu_speedup_verified']


@pytest.mark.parametrize('change',['missing-row','count','isolation','handoff','audit','source','row'])
def test_incomplete_or_changed_evidence_rejected(monkeypatch,change):
    original=module.read_json
    def altered(path,*args):
        a=copy.deepcopy(original(path,*args))
        if Path(path)==BASE/'batch-broadphase-v1/audit.json':
            if change=='missing-row':a['records'].pop()
            if change=='count':a['kinematics_environments']=304
            if change=='isolation':a['invalid_environment_isolation_verified']=False
            if change=='handoff':a['original_c_kinematics_handoff_verified']=False
            if change=='audit':a['independent_broadphase_verified']=False
            if change=='source':a['sources_sha256'][str(BASE/'batch-broadphase-v1/native.json')]='bad'
            if change=='row':a['records'][0]['independent_verified']=False
        return a
    monkeypatch.setattr(module,'read_json',altered)
    assert not module.status(BASE)['broadphase_verified']
