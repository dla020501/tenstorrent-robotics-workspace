"""Exact-C replacement evidence for remaining historical SAT mesh providers."""
from pathlib import Path
from .storage import ROOT, read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed, live


def status(folder):
    folder = Path(folder)
    c, n, a = (read_json(folder / name, {}) for name in ('contract.json', 'native.json', 'audit.json'))
    current = bool(c.get('passed') and len(c.get('groups', [])) == 10 and c.get('pairs') == 458
        and c.get('pair_cases') == 20610 and len(c.get('cases', [])) == 450
        and closed(c.get('sources_sha256')) and closed(c.get('recorded_sources_sha256'))
        and c.get('files_sha256') and all(Path(name).name == name for name in c['files_sha256'])
        and closed({str(folder / name): sha for name, sha in c['files_sha256'].items()}))
    verified = bool(current and n.get('native_outputs_recorded') and n.get('state') == 'awaiting-independent-cpu-audit'
        and n.get('contract_sha256') == digest(folder / 'contract.json')
        and [r.get('case') for r in n.get('cases', [])] == list(range(450))
        and a.get('passed') and a.get('native_geometry_verified') and a.get('pair_cases') == 20610
        and a.get('contract_sha256') == digest(folder / 'contract.json')
        and a.get('native_sha256') == digest(folder / 'native.json')
        and a.get('auditor_sha256') == digest(ROOT / 'tt_isaac/mujoco_cad_legacy_scene.py')
        and [r.get('case') for r in a.get('cases', [])] == list(range(450)))
    if verified:
        for spec, actual, audit in zip(c['cases'], n['cases'], a['cases'], strict=True):
            name = actual.get('output_file', '')
            verified = bool(verified and audit.get('passed') and actual.get('group') == spec['group'] == audit.get('group')
                and audit.get('pairs') == spec['stop'] - spec['start'] and actual.get('direct_device_geometry')
                and audit.get('direct_device_geometry') and name == audit.get('output_file') and Path(name).name == name
                and actual.get('output_sha256') == audit.get('output_sha256')
                and closed({str(folder / name): actual.get('output_sha256')})
                and (spec['kind'] != 'static-loaded-contact' or audit.get('contacts', 0) > 0))
    running = live(n, 'tt_isaac.mujoco_cad_legacy_scene')
    return dict(source_current=current, native_geometry_verified=verified, cases=len(n.get('cases', [])),
        audited_cases=len(a.get('cases', [])), pair_cases=a.get('pair_cases', 0), groups=10, pairs=458,
        state='checked' if verified else a.get('state', n.get('state', 'prepared' if c else 'pending')),
        live=running, pid=n.get('pid') if running else None, error=a.get('error', n.get('error')),
        connected_physics_verified=False, speedup_verified=False, task_success=False)


def require(folder):
    if not status(folder)['native_geometry_verified']:
        raise ValueError('Every legacy mesh provider requires completed current native geometry and independent C audit')
