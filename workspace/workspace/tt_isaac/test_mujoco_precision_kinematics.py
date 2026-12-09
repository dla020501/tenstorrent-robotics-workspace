"""Actual full-body device transforms retain their component-only scope."""
import pytest
from fastapi.testclient import TestClient
from .storage import ROOT,read_json,write_json
from .decplm_parameter_world import digest
from .mujoco_precision_kinematics_status import status
from .mujoco_cad_connected_status import status as connected_status
from . import web

BASE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive/precision-kinematics-v1'


def test_actual_full_scene_device_kinematics_and_independent_c():
    s=status(BASE)
    assert s['cpu_verified'] and s['compiled'] and s['native_verified'] and s['cases']==145
    assert (s['bodies'],s['joints'],s['geometries'],s['sites'])==(54,39,118,2)
    assert s['maximum_raw_error']<1e-14 and s['static_stack_bytes']==1296
    assert not s['connected_physics_verified'] and not s['speedup_verified'] and not s['task_success']


@pytest.fixture
def component(tmp_path):
    for name in ('contract.json','device-contract.json','native.json','audit.json'):
        write_json(tmp_path/name,read_json(BASE/name))
    c,d,n=(read_json(tmp_path/name) for name in ('contract.json','device-contract.json','native.json'))
    for name in set(c['files_sha256'])|set(d['outputs_sha256'])|{row['file'] for row in n['cases']}:
        (tmp_path/name).symlink_to(BASE/name)
    return tmp_path


@pytest.mark.parametrize('change',['case','raw','fields','auditor','source','compiler'])
def test_full_kinematic_credit_requires_all_states_fields_and_original_c(component,change):
    d,n,a=(read_json(component/name) for name in ('device-contract.json','native.json','audit.json'))
    if change=='case':n['cases'].pop()
    if change=='raw':n['cases'][0]['output_sha256']=a['cases'][0]['output_sha256']='changed'
    if change=='fields':a['cases'][0]['errors'].pop('site_xpos')
    if change=='auditor':a['auditor_sha256']='changed'
    if change=='source':n['sources_sha256']={'/missing/source':'changed'}
    if change=='compiler':d['compiler_sha256']='changed'
    write_json(component/'device-contract.json',d)
    n['contract_sha256']=a['contract_sha256']=digest(component/'contract.json')
    n['device_contract_sha256']=digest(component/'device-contract.json')
    write_json(component/'native.json',n);a['native_sha256']=digest(component/'native.json')
    write_json(component/'audit.json',a)
    assert not status(component)['native_verified']


def test_v5_keeps_full_continuations_and_each_observed_failure(tmp_path):
    s=connected_status(tmp_path/'cad-connected-v5')
    assert s['expected_steps']==dict(cases=25,own_state=64,continuations=256,forced_switches=16)
    assert not s['connected_physics_verified'] and not s['independent_c_audit_verified']


def test_kinematic_and_v5_proof_routes_are_json_only(tmp_path,monkeypatch):
    monkeypatch.setattr(web,'DATA',tmp_path);client=TestClient(web.app)
    base=tmp_path/'source_nominal/decplm/mujoco-adaptive'
    for stage,folder,names in [('precision-kinematics','precision-kinematics-v1',('contract.json','device-contract.json','native.json','audit.json')),
        ('cad-connected-v5','cad-connected-v5',('contract.json','native.json','audit.json'))]:
        for name in names:
            write_json(base/folder/name,{'passed':False})
            assert client.get(f'/api/decplm/mujoco-mesh/reference/{stage}/{name}').status_code==200
        for name in ('portable.so','actual-0.npz','kinematics-bh.o'):
            assert client.get(f'/api/decplm/mujoco-mesh/reference/{stage}/{name}').status_code==404
