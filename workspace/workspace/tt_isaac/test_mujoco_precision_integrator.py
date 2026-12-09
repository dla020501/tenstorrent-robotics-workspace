"""Actual FP64 device state, independent C proof, and revoked proof coverage."""
import pytest
from fastapi.testclient import TestClient
from .storage import ROOT, read_json, write_json
from .decplm_parameter_world import digest
from .mujoco_precision_integrator_status import status
from .mujoco_cad_connected_status import status as connected_status
from . import web

BASE = ROOT / 'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive/precision-integrator-v1'


def test_actual_native_integrator_matches_independent_original_c_without_full_world_credit():
    s = status(BASE)
    assert s['cpu_verified'] and s['compiled'] and s['native_verified']
    assert s['cases'] == 88 and s['persistent_steps'] == 64 and s['maximum_raw_error'] == 0
    assert s['raw_state_doubles'] == 112 and s['static_stack_bytes'] == 464
    assert not s['connected_physics_verified'] and not s['speedup_verified'] and not s['task_success']


@pytest.fixture
def component(tmp_path):
    for name in ('contract.json', 'device-contract.json', 'native.json', 'audit.json'):
        write_json(tmp_path / name, read_json(BASE / name))
    c, d, n = (read_json(tmp_path / name) for name in ('contract.json', 'device-contract.json', 'native.json'))
    names = set(c['files_sha256']) | set(d['outputs_sha256']) | {row['file'] for key in ('cases', 'persistent_steps') for row in n[key]}
    for name in names:
        (tmp_path / name).symlink_to(BASE / name)
    graph = tmp_path / 'acceleration/codegen/graph_0/main.py'
    graph.parent.mkdir(parents=True)
    graph.symlink_to(BASE / 'acceleration/codegen/graph_0/main.py')
    return tmp_path


@pytest.mark.parametrize('change', ['case', 'persistent', 'raw', 'velocity-bound', 'auditor', 'compile', 'source'])
def test_integrator_credit_requires_all_original_states_and_independent_c(component, change):
    c, d, n, a = (read_json(component / name) for name in ('contract.json', 'device-contract.json', 'native.json', 'audit.json'))
    if change == 'case':
        n['cases'].pop()
    if change == 'persistent':
        a['persistent_steps'].pop()
    if change == 'raw':
        n['cases'][0]['output_sha256'] = a['cases'][0]['output_sha256'] = 'changed'
    if change == 'velocity-bound':
        a['cases'][0]['velocity_error'] = .001
    if change == 'auditor':
        a['auditor_sha256'] = 'changed'
    if change == 'compile':
        d['compiler_sha256'] = 'changed'
    if change == 'source':
        n['sources_sha256'] = {'/missing/source': 'changed'}
    write_json(component / 'contract.json', c)
    write_json(component / 'device-contract.json', d)
    n['contract_sha256'] = a['contract_sha256'] = digest(component / 'contract.json')
    n['device_contract_sha256'] = digest(component / 'device-contract.json')
    write_json(component / 'native.json', n)
    a['native_sha256'] = digest(component / 'native.json')
    write_json(component / 'audit.json', a)
    assert not status(component)['native_verified']


def test_v4_continuous_scope_keeps_all_old_cases_and_raw_state_requirement(tmp_path):
    s = connected_status(tmp_path / 'cad-connected-v4')
    assert s['expected_steps'] == dict(cases=24, own_state=64, continuations=256, forced_switches=16)
    assert not s['connected_physics_verified'] and not s['independent_c_audit_verified']


def test_precision_and_new_world_routes_expose_json_evidence_only(tmp_path, monkeypatch):
    monkeypatch.setattr(web, 'DATA', tmp_path)
    root = tmp_path / 'source_nominal/decplm/mujoco-adaptive'
    client = TestClient(web.app)
    for stage, folder, names in [('precision-integrator', 'precision-integrator-v1', ('contract.json', 'device-contract.json', 'native.json', 'audit.json')),
        ('cad-connected-v4', 'cad-connected-v4', ('contract.json', 'native.json', 'audit.json'))]:
        for name in names:
            write_json(root / folder / name, {'passed': False})
            assert client.get(f'/api/decplm/mujoco-mesh/reference/{stage}/{name}').status_code == 200
        for name in ('portable.so', 'case-0.npz', 'integrator-bh.o', 'actual-0.npz'):
            assert client.get(f'/api/decplm/mujoco-mesh/reference/{stage}/{name}').status_code == 404
