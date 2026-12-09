"""Closed physical FP64 integrator evidence; full physics requires its own run."""
import math
from pathlib import Path
from .storage import ROOT, read_json
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed, live


def status(folder):
    folder = Path(folder)
    c, d, n, a = (read_json(folder / name, {}) for name in ('contract.json', 'device-contract.json', 'native.json', 'audit.json'))
    cpu = bool(c.get('passed') and c.get('cpu_f64_port_verified') and len(c.get('cases', [])) == 88
        and closed(c.get('sources_sha256')) and closed(c.get('recorded_sources_sha256'))
        and closed({str(folder / name): sha for name, sha in c.get('files_sha256', {}).items()})
        and c.get('transformation', {}).get('graph_sha256') == digest(folder / 'acceleration/codegen/graph_0/main.py'))
    compiled = bool(cpu and d.get('passed') and closed(d.get('sources_sha256')) and closed(d.get('header_dependencies_sha256'))
        and d.get('compiler_sha256') == digest('/opt/tenstorrent/sfpi/compiler/bin/riscv-tt-elf-g++')
        and closed({str(folder / name): sha for name, sha in d.get('outputs_sha256', {}).items()})
        and 0 < d.get('all_emitted_frame_sum_bytes', 0) <= 6144
        and d['all_emitted_frame_sum_bytes'] == sum(row['bytes'] for row in d.get('frames', []))
        and all(row.get('kind') == 'static' for row in d.get('frames', [])))
    verified = bool(compiled and n.get('passed') and n.get('native_verified') and n.get('state') == 'checked'
        and closed(n.get('sources_sha256')) and n.get('persistent_f64_accumulation_verified')
        and n.get('contract_sha256') == digest(folder / 'contract.json')
        and n.get('device_contract_sha256') == digest(folder / 'device-contract.json')
        and n.get('graph_sha256') == c['transformation']['graph_sha256']
        and a.get('passed') and a.get('independent_original_c_verified')
        and a.get('native_sha256') == digest(folder / 'native.json')
        and a.get('contract_sha256') == digest(folder / 'contract.json')
        and a.get('auditor_sha256') == digest(ROOT / 'tt_isaac/mujoco_precision_integrator_audit.py'))
    if verified:
        for key, field, count in [('cases', 'case', 88), ('persistent_steps', 'index', 64)]:
            actual, audit = n.get(key, []), a.get(key, [])
            verified = bool(verified and [r.get(field) for r in actual] == list(range(count))
                and [r.get(field) for r in audit] == list(range(count)))
            for row, checked in zip(actual, audit):
                name = row.get('file', '')
                verified = bool(verified and row.get('passed') and checked.get('passed')
                    and name == checked.get('file') and Path(name).name == name
                    and row.get('output_sha256') == checked.get('output_sha256')
                    and closed({str(folder / name): row.get('output_sha256')})
                    and math.isfinite(checked.get('raw_error', math.inf)) and checked['raw_error'] <= 1e-12)
                if key == 'cases':
                    verified = bool(verified and 0 <= checked.get('velocity_error', math.inf) < 1e-3)
    running = live(n, 'tt_isaac.mujoco_precision_integrator_device')
    return dict(cpu_verified=cpu, compiled=compiled, native_verified=verified, cases=len(n.get('cases', [])),
        persistent_steps=len(n.get('persistent_steps', [])), raw_state_doubles=112, static_stack_bytes=d.get('all_emitted_frame_sum_bytes'),
        maximum_raw_error=a.get('maximum_raw_error') if verified else None,
        state='checked' if verified else n.get('state', 'prepared' if compiled else 'pending'),
        live=running, pid=n.get('pid') if running else None, error=n.get('error', a.get('error')),
        connected_physics_verified=False, speedup_verified=False, task_success=False,
        scope='Device FP64 accumulation and original C pose integration; visible physics tensors remain FP32, full trajectory separate')
