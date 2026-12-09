"""Closed direct-geometry evidence, kept separate from continuous dynamics."""
from pathlib import Path
from .storage import ROOT, read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed, live


def status(folder):
    folder = Path(folder)
    c = read_json(folder / 'contract.json', {})
    n = read_json(folder / 'native.json', {})
    a = read_json(folder / 'audit.json', {})
    prepared = bool(c.get('passed') and len(c.get('cases', [])) == 1008
        and len(c.get('groups', [])) == 24 and c.get('pairs') == 425 and c.get('pair_cases') == 17850
        and closed(c.get('sources_sha256')) and closed(c.get('recorded_sources_sha256'))
        and closed({str(folder / name): sha for name, sha in c.get('files_sha256', {}).items()
                    if Path(name).name == name})
        and all(Path(name).name == name for name in c.get('files_sha256', {})))
    recorded = bool(prepared and n.get('native_outputs_recorded')
        and n.get('state') == 'awaiting-independent-cpu-audit'
        and n.get('contract_sha256') == digest(folder / 'contract.json')
        and [r.get('case') for r in n.get('cases', [])] == list(range(1008)))
    verified = bool(recorded and a.get('passed') and a.get('native_geometry_verified')
        and a.get('state') == 'checked' and a.get('pair_cases') == 17850
        and a.get('contract_sha256') == digest(folder / 'contract.json')
        and a.get('native_sha256') == digest(folder / 'native.json')
        and a.get('auditor_sha256') == digest(ROOT / 'tt_isaac/mujoco_cad_scene.py')
        and [r.get('case') for r in a.get('cases', [])] == list(range(1008)))
    if verified:
        for spec, actual, audit in zip(c['cases'], n['cases'], a['cases'], strict=True):
            name = actual.get('output_file', '')
            verified = bool(verified and audit.get('passed') and actual.get('direct_device_geometry')
                and audit.get('direct_device_geometry') and actual.get('group') == spec['group'] == audit.get('group')
                and audit.get('pairs') == spec['stop'] - spec['start']
                and name == audit.get('output_file') and Path(name).name == name
                and actual.get('output_sha256') == audit.get('output_sha256')
                and closed({str(folder / name): actual.get('output_sha256')}))
    running = live(n, 'tt_isaac.mujoco_cad_scene')
    return dict(prepared=prepared, native_outputs_recorded=recorded, native_geometry_verified=verified,
        groups=24, pairs=425, cases=len(n.get('cases', [])), audited_cases=len(a.get('cases', [])),
        pair_cases=a.get('pair_cases', 0), state='checked' if verified else a.get('state', n.get('state', 'pending')),
        live=running, pid=n.get('pid') if running else None, error=a.get('error', n.get('error')),
        connected_physics_verified=False, speedup_verified=False, task_success=False)
