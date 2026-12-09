"""CPU-only rounding sensitivity evidence, with no implicit native credit."""
from pathlib import Path
from .storage import ROOT, read_json
from .mujoco_g29_status import closed
from .decplm_parameter_world import digest


def status(folder):
    folder = Path(folder)
    r = read_json(folder / 'reference.json', {})
    cases = r.get('cases', [])
    verified = bool(r.get('passed') and not r.get('acceptance_bounds_changed', True)
        and closed(r.get('sources_sha256')) and closed(r.get('inputs_sha256'))
        and r.get('outputs_sha256') and all(Path(name).name == name for name in r['outputs_sha256'])
        and closed({str(folder / name): sha for name, sha in r['outputs_sha256'].items()})
        and len(cases) == 12 and {(row.get('seed'), row.get('variant')) for row in cases} ==
            {(i, v) for i in range(4) for v in ('original-f64', 'rounded-state', 'rounded-state-warmstart')}
        and all(row.get('steps') == 64 for row in cases)
        and all(row.get('maximum_errors') == dict(qpos=0.0, qvel=0.0) for row in cases if row['variant'] == 'original-f64')
        and str(ROOT / 'tt_isaac/mujoco_cad_precision_reference.py') in r.get('sources_sha256', {})
        and r['sources_sha256'][str(ROOT / 'tt_isaac/mujoco_cad_precision_reference.py')] == digest(ROOT / 'tt_isaac/mujoco_cad_precision_reference.py'))
    return dict(verified=verified, cases=len(cases), bound_exceedances=[row for row in cases if row.get('first_original_bound_exceeded')] if verified else [],
        native_verified=False, connected_physics_verified=False, task_success=False, acceptance_bounds_changed=False,
        scope='Separate CPU state-rounding sensitivity; does not reproduce all native FP32 arithmetic or establish the native error cause')
