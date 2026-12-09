from pathlib import Path
import copy
import pytest
from tt_isaac.storage import ROOT
from tt_isaac import mujoco_preconstraint_gather_connected_status as module

BASE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive/preconstraint-gather-connected-v1'


def test_complete_original_scene_and_c_audit():
    s=module.status(BASE)
    assert s['source_current'] and s['connected_physics_verified'] and s['independent_c_audit_verified']
    assert s['passed_steps']==dict(cases=26,own_state=64,continuations=256,forced_switches=16)
    assert s['packed_steps_verified']>0
    assert not s['speedup_verified'] and not s['task_success']


@pytest.mark.parametrize('change',['missing_step','velocity','selection_audit','force_switch','audit_hash'])
def test_connected_gate_requires_full_evidence(monkeypatch,change):
    read=module.read_json
    def altered(path,*args):
        value=copy.deepcopy(read(path,*args))
        if Path(path).name=='native.json':
            if change=='missing_step':value['continuations'].pop()
            if change=='velocity':value['continuations'][-1]['errors']['qvel']=.001
            if change=='force_switch':value['forced_switches'][1]['info']['constraint_rows']=228
        if Path(path).name=='audit.json':
            if change=='selection_audit':value['device_contact_selection_and_force_mapping_verified']=False
            if change=='audit_hash':value['auditor_sha256']='bad'
        return value
    monkeypatch.setattr(module,'read_json',altered)
    assert not module.status(BASE)['connected_physics_verified']
