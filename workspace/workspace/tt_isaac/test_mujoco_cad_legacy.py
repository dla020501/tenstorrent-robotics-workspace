"""Real exact-C replacement evidence and the preserved continuous failure."""
import pytest
from .storage import ROOT, read_json, write_json
from .decplm_parameter_world import digest
from .mujoco_cad_legacy_status import status, require
from .mujoco_cad_connected_status import status as connected_status

BASE = ROOT / 'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive'


def test_actual_legacy_mesh_geometry_pass_does_not_erase_failed_continuation():
    s = status(BASE / 'cad-legacy-scene-v1')
    assert s['native_geometry_verified'] and s['cases'] == s['audited_cases'] == 450
    assert s['groups'] == 10 and s['pairs'] == 458 and s['pair_cases'] == 20610
    assert not s['connected_physics_verified'] and not s['speedup_verified'] and not s['task_success']
    failed = connected_status(BASE / 'cad-connected-v2')
    assert failed['source_current'] and failed['state'] == 'failed'
    assert failed['passed_steps'] == dict(cases=22, own_state=64, continuations=44, forced_switches=0)
    assert failed['last_attempt']['index'] == 44 and failed['last_attempt']['errors']['qvel'] > .3
    assert not failed['connected_physics_verified'] and not failed['independent_c_audit_verified']


@pytest.fixture
def legacy(tmp_path):
    source = BASE / 'cad-legacy-scene-v1'
    for name in ('contract.json', 'native.json', 'audit.json'):
        write_json(tmp_path / name, read_json(source / name))
    c, n = read_json(tmp_path / 'contract.json'), read_json(tmp_path / 'native.json')
    for name in set(c['files_sha256']) | {row['output_file'] for row in n['cases']}:
        (tmp_path / name).symlink_to(source / name)
    return tmp_path


@pytest.mark.parametrize('change', ['coverage', 'loaded-contact', 'raw', 'source', 'group'])
def test_legacy_geometry_rejects_missing_changed_or_unloaded_evidence(legacy, change):
    c = read_json(legacy / 'contract.json')
    n = read_json(legacy / 'native.json')
    a = read_json(legacy / 'audit.json')
    if change == 'coverage':
        a['cases'].pop()
    if change == 'loaded-contact':
        index = next(i for i, spec in enumerate(c['cases']) if spec['kind'] == 'static-loaded-contact')
        a['cases'][index]['contacts'] = 0
    if change == 'raw':
        n['cases'][0]['output_sha256'] = a['cases'][0]['output_sha256'] = 'changed'
    if change == 'source':
        c['sources_sha256'] = {'/missing/source': 'changed'}
    if change == 'group':
        a['cases'][0]['group'] = 'g999'
    write_json(legacy / 'contract.json', c)
    a['contract_sha256'] = n['contract_sha256'] = digest(legacy / 'contract.json')
    write_json(legacy / 'native.json', n)
    a['native_sha256'] = digest(legacy / 'native.json')
    write_json(legacy / 'audit.json', a)
    assert not status(legacy)['native_geometry_verified']


def test_missing_legacy_geometry_is_rejected_before_physical_construction(tmp_path):
    with pytest.raises(ValueError, match='completed current native geometry'):
        require(tmp_path)


@pytest.mark.parametrize('profile,module', [('cad-connected-v1','tt_isaac.mujoco_cad_connected'),
    ('cad-connected-v2','tt_isaac.mujoco_cad_connected_v2'), ('cad-connected-v3','tt_isaac.mujoco_cad_connected_v3'),
    ('cad-connected-v4','tt_isaac.mujoco_cad_connected_v4'),('cad-connected-v5','tt_isaac.mujoco_cad_connected_v5')])
def test_current_worker_guard_checks_its_exact_cli_module(tmp_path, monkeypatch, profile, module):
    from . import mujoco_cad_connected_status as reader
    checked = []
    monkeypatch.setattr(reader, 'live', lambda record, name: checked.append(name) or False)
    assert not reader.status(tmp_path/profile)['live']
    assert checked == [module]


def test_independent_cpu_precision_probe_never_receives_native_credit():
    from .mujoco_cad_precision_status import status as precision_status
    s = precision_status(BASE/'cad-precision-reference-v1')
    assert s['verified'] and s['cases'] == 12 and len(s['bound_exceedances']) == 2
    assert all(row['seed'] == 2 and row['first_original_bound_exceeded']['index'] == 63 for row in s['bound_exceedances'])
    assert not s['native_verified'] and not s['connected_physics_verified'] and not s['acceptance_bounds_changed']


def test_missing_precision_probe_has_no_preparation_or_native_credit(tmp_path):
    from .mujoco_cad_precision_status import status as precision_status
    s = precision_status(tmp_path)
    assert not s['verified'] and not s['native_verified'] and not s['task_success']
