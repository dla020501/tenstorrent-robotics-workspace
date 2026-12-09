"""Actual geometry closure and honest separation from continuous physics."""
from fastapi.testclient import TestClient
import pytest
from .storage import ROOT, read_json, write_json
from .decplm_parameter_world import digest
from .mujoco_cad_scene_status import status
from .mujoco_cad_connected_status import status as connected_status
from . import web

BASE = ROOT / 'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive'


def test_actual_extended_geometry_has_complete_device_and_independent_c_evidence():
    r = status(BASE / 'cad-extended-scene-v1')
    assert r['native_geometry_verified'] and r['cases'] == r['audited_cases'] == 1008
    assert r['groups'] == 24 and r['pairs'] == 425 and r['pair_cases'] == 17850
    assert not r['connected_physics_verified'] and not r['speedup_verified'] and not r['task_success']


@pytest.fixture
def geometry(tmp_path):
    source = BASE / 'cad-extended-scene-v1'
    for name in ('contract.json', 'native.json', 'audit.json'):
        write_json(tmp_path / name, read_json(source / name))
    c = read_json(tmp_path / 'contract.json')
    n = read_json(tmp_path / 'native.json')
    for name in set(c['files_sha256']) | {r['output_file'] for r in n['cases']}:
        (tmp_path / name).symlink_to(source / name)
    return tmp_path


@pytest.mark.parametrize('change', ['missing-native', 'missing-audit', 'raw', 'pair-count', 'group', 'source'])
def test_geometry_rejects_incomplete_changed_or_misassociated_evidence(geometry, change):
    c = read_json(geometry / 'contract.json')
    n = read_json(geometry / 'native.json')
    a = read_json(geometry / 'audit.json')
    if change == 'missing-native':
        n['cases'].pop()
    if change == 'missing-audit':
        a['cases'].pop()
    if change == 'raw':
        n['cases'][0]['output_sha256'] = a['cases'][0]['output_sha256'] = 'changed'
    if change == 'pair-count':
        a['cases'][0]['pairs'] += 1
    if change == 'group':
        a['cases'][0]['group'] = 'g999'
    if change == 'source':
        c['sources_sha256'] = {'/missing/source': 'changed'}
    write_json(geometry / 'contract.json', c)
    write_json(geometry / 'native.json', n)
    a['native_sha256'] = digest(geometry / 'native.json')
    a['contract_sha256'] = n['contract_sha256'] = digest(geometry / 'contract.json')
    write_json(geometry / 'native.json', n)
    a['native_sha256'] = digest(geometry / 'native.json')
    write_json(geometry / 'audit.json', a)
    assert not status(geometry)['native_geometry_verified']


def test_component_proofs_do_not_supply_missing_continuous_physics(tmp_path):
    r = connected_status(tmp_path)
    assert not r['connected_physics_verified'] and not r['source_current']
    assert r['passed_steps'] == dict(cases=0, own_state=0, continuations=0, forced_switches=0)
    assert r['expected_steps'] == dict(cases=22, own_state=64, continuations=256, forced_switches=16)
    assert not r['speedup_verified'] and not r['task_success']


def test_new_proof_routes_expose_declared_json_only(tmp_path, monkeypatch):
    monkeypatch.setattr(web, 'DATA', tmp_path)
    client = TestClient(web.app)
    root = tmp_path / 'source_nominal/decplm/mujoco-adaptive'
    for stage, folder, files in [
        ('cad-extended-geometry', 'cad-extended-scene-v1', ('contract.json', 'native.json', 'audit.json')),
        ('cad-connected', 'cad-connected-v1', ('contract.json', 'native.json')),
        ('cad-connected-v2', 'cad-connected-v2', ('contract.json', 'native.json', 'audit.json')),
        ('cad-connected-v3', 'cad-connected-v3', ('contract.json', 'native.json', 'audit.json')),
        ('cad-legacy-geometry', 'cad-legacy-scene-v1', ('contract.json', 'native.json', 'audit.json')),
        ('cad-precision', 'cad-precision-reference-v1', ('reference.json',))]:
        for name in files:
            write_json(root / folder / name, {'passed': False})
            assert client.get(f'/api/decplm/mujoco-mesh/reference/{stage}/{name}').status_code == 200
        for name in ('actual-0.npz', 'oracle.so', 'geometry.npz', 'main.py'):
            assert client.get(f'/api/decplm/mujoco-mesh/reference/{stage}/{name}').status_code == 404
