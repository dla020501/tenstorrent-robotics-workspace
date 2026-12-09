"""Continuous full-scene CAD evidence; component passes never imply this pass."""
import math
from pathlib import Path
from .storage import ROOT, read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed, live


def status(folder):
    folder = Path(folder)
    c = read_json(folder / 'contract.json', {})
    n = read_json(folder / 'native.json', {})
    a = read_json(folder / 'audit.json', {})
    saved_cases = {'cad-connected-v3': 23, 'cad-connected-v4': 24, 'cad-connected-v5': 25, 'cad-connected-v6': 26, 'preconstraint-gather-connected-v1': 26}.get(folder.name, 22)
    total_steps = saved_cases + 64 + 256 + 16
    current = bool(c.get('passed') and len(c.get('cases', [])) == saved_cases
        and len(c.get('trajectories', [])) == 4 and c.get('own_state_steps') == 64
        and c.get('forced_switch_steps') == 16 and c.get('qpos_absolute_bound') == 1e-4
        and c.get('qvel_absolute_bound') == 1e-3 and closed(c.get('sources_sha256'))
        and closed(c.get('recorded_sources_sha256')) and c.get('files_sha256')
        and all(Path(name).name == name for name in c['files_sha256'])
        and closed({str(folder / name): sha for name, sha in c['files_sha256'].items()}))
    current = bool(current and n.get('contract_sha256') == digest(folder / 'contract.json'))
    records = {key: n.get(key, []) for key in ('cases', 'own_state', 'continuations', 'forced_switches')}
    expected = dict(cases=saved_cases, own_state=64, continuations=256, forced_switches=16)
    passed = {}
    for key, rows in records.items():
        count = 0
        for index, row in enumerate(rows):
            name = row.get('output_file', '')
            identity = (row.get('case') == index if key == 'cases' else
                        (row.get('seed'), row.get('index')) == divmod(index, 64) if key == 'continuations' else
                        row.get('index') == index)
            valid = bool(current and identity and index < expected[key] and row.get('passed')
                and row.get('all_original_broadphase_flags_exact') and row.get('expanded_force_observation_shape_exact')
                and Path(name).name == name and closed({str(folder / name): row.get('output_sha256')})
                and all(math.isfinite(row.get('errors', {}).get(k, math.inf))
                        and 0 <= row['errors'][k] < c[k + '_absolute_bound'] for k in ('qpos', 'qvel')))
            if key == 'forced_switches':
                info = row.get('info', {})
                valid = bool(valid and (info.get('contact_storage'), info.get('constraint_rows')) ==
                             (('full', 37521) if index % 2 else ('ground', 246)))
            if not valid:
                break
            count += 1
        passed[key] = count
    native_verified = bool(current and n.get('passed') and n.get('state') == 'checked'
        and n.get('connected_physics_verified') and all(passed[k] == expected[k] == len(records[k]) for k in expected))
    audit_verified = bool(native_verified and a.get('passed') and a.get('state') == 'checked'
        and a.get('connected_physics_verified') and a.get('physics_steps') == total_steps
        and a.get('independent_c_reference_replayed') and a.get('all_original_broadphase_flags_exact')
        and a.get('all_original_observer_rows_preserved') and len(a.get('rows', [])) == total_steps
        and all(row.get('passed') for row in a['rows']) and a.get('native_sha256') == digest(folder / 'native.json')
        and a.get('contract_sha256') == digest(folder / 'contract.json')
        and a.get('auditor_sha256') == digest(ROOT / 'tt_isaac/mujoco_preconstraint_gather_connected_audit.py'))
    verified = bool(native_verified and audit_verified)
    if folder.name in ('cad-connected-v4', 'cad-connected-v5', 'cad-connected-v6', 'preconstraint-gather-connected-v1'):
        audit_verified = bool(audit_verified and a.get('private_f64_state_continuity_verified'))
        if folder.name in ('cad-connected-v5','cad-connected-v6','preconstraint-gather-connected-v1'):
            audit_verified = bool(audit_verified and a.get('original_c_kinematics_verified'))
        if folder.name in ('cad-connected-v6','preconstraint-gather-connected-v1'):
            audit_verified = bool(audit_verified and a.get('implicit_acceleration_continuity_verified')
                and a.get('device_contact_selection_and_force_mapping_verified') and a.get('original_full_fallback_switches_verified') and a.get('packed_steps_verified',0)>0)
        verified = bool(native_verified and audit_verified)
    module = {'cad-connected-v2': 'tt_isaac.mujoco_cad_connected_v2',
              'cad-connected-v3': 'tt_isaac.mujoco_cad_connected_v3',
              'cad-connected-v4': 'tt_isaac.mujoco_cad_connected_v4',
              'cad-connected-v5': 'tt_isaac.mujoco_cad_connected_v5',
              'cad-connected-v6': 'tt_isaac.mujoco_cad_connected_v6', 'preconstraint-gather-connected-v1': 'tt_isaac.mujoco_preconstraint_gather_connected'}.get(folder.name, 'tt_isaac.mujoco_cad_connected')
    running = live(n, module)
    state = 'awaiting-independent-c-audit' if native_verified and not audit_verified else n.get('state', 'prepared' if c else 'pending')
    return dict(source_current=current, state=state,
        live=running, pid=n.get('pid') if running else None, error=n.get('error'),
        connected_physics_verified=verified, native_connected_verified=native_verified,
        independent_c_audit_verified=audit_verified, audit_error=a.get('error'), passed_steps=passed, expected_steps=expected,
        last_attempt=n.get('last_attempt'), packed_steps_verified=a.get('packed_steps_verified',0), supported_groups=46, constraint_rows=37521,
        physics_cpu_fallback=False, speedup_verified=False, task_success=False,
        scope='Complete original scene; held-control continuous physics checks, separate from original policy/task success')
