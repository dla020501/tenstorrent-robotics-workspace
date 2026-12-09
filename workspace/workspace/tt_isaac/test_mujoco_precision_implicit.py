"""Same-equation implicit proof and its separation from continuous fidelity."""
import pytest
from fastapi.testclient import TestClient
from .storage import ROOT,read_json,write_json
from .decplm_parameter_world import digest
from .mujoco_precision_implicit_status import status
from .mujoco_cad_connected_status import status as connected_status
from . import web

BASE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive'


def test_actual_implicit_matches_independent_original_c_without_trajectory_credit():
    s=status(BASE/'precision-implicit-v1')
    assert s['cpu_verified'] and s['compiled'] and s['native_verified'] and s['cases']==92
    assert (s['dofs'],s['actuators'])==(54,36) and s['maximum_raw_error']==0.
    assert 0<s['static_stack_bytes']<=6144
    assert not s['physics_cpu_fallback'] and not s['connected_physics_verified'] and not s['speedup_verified'] and not s['task_success']


@pytest.fixture
def component(tmp_path):
    source=BASE/'precision-implicit-v1'
    for name in ('contract.json','device-contract.json','native.json','audit.json'):
        write_json(tmp_path/name,read_json(source/name))
    c,d,n=(read_json(tmp_path/name) for name in ('contract.json','device-contract.json','native.json'))
    for name in set(c['files_sha256'])|set(d['outputs_sha256'])|{r['file'] for r in n['cases']}:
        (tmp_path/name).symlink_to(source/name)
    return tmp_path


@pytest.mark.parametrize('change',['case','raw','residual','original-c','auditor','source','compiler','actuators'])
def test_implicit_proof_rejects_incomplete_modified_or_inaccurate_evidence(component,change):
    c,d,n,a=(read_json(component/name) for name in ('contract.json','device-contract.json','native.json','audit.json'))
    if change=='case':a['cases'].pop()
    if change=='raw':n['cases'][0]['output_sha256']=a['cases'][0]['output_sha256']='changed'
    if change=='residual':a['cases'][0]['residual']=1e-3
    if change=='original-c':a['cases'][0]['original_c_error']=1e-3
    if change=='auditor':a['auditor_sha256']='changed'
    if change=='source':n['sources_sha256']={'/missing/source':'changed'}
    if change=='compiler':d['compiler_sha256']='changed'
    if change=='actuators':c['actuators']=12
    write_json(component/'contract.json',c);write_json(component/'device-contract.json',d)
    n['contract_sha256']=a['contract_sha256']=digest(component/'contract.json')
    n['device_contract_sha256']=digest(component/'device-contract.json')
    write_json(component/'native.json',n);a['native_sha256']=digest(component/'native.json')
    write_json(component/'audit.json',a)
    assert not status(component)['native_verified']


def test_v6_preserves_all_previous_continuations_and_adds_observed_v5_failure(tmp_path,monkeypatch):
    from . import mujoco_cad_connected_status as reader
    modules=[];monkeypatch.setattr(reader,'live',lambda record,module:modules.append(module) or False)
    s=reader.status(tmp_path/'cad-connected-v6')
    assert s['expected_steps']==dict(cases=26,own_state=64,continuations=256,forced_switches=16)
    assert modules==['tt_isaac.mujoco_cad_connected_v6']
    assert not s['connected_physics_verified'] and not s['independent_c_audit_verified']
    old=connected_status(BASE/'cad-connected-v5')
    assert old['source_current'] and old['state']=='failed' and old['passed_steps']['continuations']==191
    assert old['last_attempt']['errors']['qvel']>1e-3


def test_actual_private_reset_order_has_independent_original_c_evidence():
    folder=BASE/'cad-private-reset-v1'
    n,a=(read_json(folder/name) for name in ('native.json','audit.json'))
    assert n['state']==a['state']=='checked' and n['passed'] and a['passed']
    assert a['private_reset_order_verified'] and a['independent_original_c_verified'] and len(a['cases'])==4
    assert a['native_sha256']==digest(folder/'native.json')
    assert a['auditor_sha256']==digest(ROOT/'tt_isaac/mujoco_cad_reset_audit.py')
    assert not a['connected_physics_verified'] and not a['task_success']


def test_implicit_reset_and_v6_routes_expose_json_only(tmp_path,monkeypatch):
    monkeypatch.setattr(web,'DATA',tmp_path);client=TestClient(web.app)
    base=tmp_path/'source_nominal/decplm/mujoco-adaptive'
    for stage,folder,names in [('precision-implicit','precision-implicit-v1',('contract.json','device-contract.json','native.json','audit.json')),
        ('cad-connected-v6','cad-connected-v6',('contract.json','native.json','audit.json')),
        ('cad-private-reset','cad-private-reset-v1',('contract.json','native.json','audit.json'))]:
        for name in names:
            write_json(base/folder/name,{'passed':False})
            assert client.get(f'/api/decplm/mujoco-mesh/reference/{stage}/{name}').status_code==200
        for name in ('portable.so','actual-0.npz','implicit-bh.o'):
            assert client.get(f'/api/decplm/mujoco-mesh/reference/{stage}/{name}').status_code==404
