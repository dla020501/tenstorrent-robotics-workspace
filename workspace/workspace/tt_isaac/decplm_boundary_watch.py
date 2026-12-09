"""Preserve actual live NPU checkpoints and audit their authored motor bounds.

Reads atomic checkpoint files only. Never opens a device, changes a task state,
or supplies CPU results to the simulator. Missing samples stay explicitly missing.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import time

import numpy as np

from .storage import DATA, now, read_json, write_json


def watch(identifier):
    import mujoco
    from .jax_implicit_drive import specification
    from .jax_velocity_limits import source_limits
    from .jax_coupled_drive import POLICY
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}', identifier):
        raise ValueError('Invalid run identifier')
    root = DATA/'decplm'
    source = root/'rollouts'/identifier
    initial = read_json(source/'status.json', {})
    pid = initial.get('pid')
    if not pid:
        raise ValueError('Require an existing native task process')
    directory = source/'boundaries'
    directory.mkdir(exist_ok=False)
    model_path = root/'scene-mjx.mjb'
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    model = mujoco.MjModel.from_binary_path(str(model_path))
    spec = specification(model)
    dofs, limits, _ = source_limits(model)
    rows = []
    report = {'state': 'watching', 'source_run': identifier, 'source_pid': pid,
              'pid': os.getpid(), 'started_at': now(), 'task_success': False,
              'scope': 'Read-only saved control boundaries; no substep motor audit or independent force solve',
              'model_sha256': digest, 'samples': rows}
    path = source/'boundary-audit.json'
    write_json(path, report)
    last = 0
    try:
        while True:
            checkpoint = source/'checkpoint.npz'
            if checkpoint.exists():
                content = checkpoint.read_bytes()
                with np.load(io.BytesIO(content), allow_pickle=False) as archive:
                    metadata = json.loads(archive['metadata'].tobytes())
                    control = metadata['control']
                    if control > last:
                        if (metadata['source_run'] != identifier or
                            metadata['provenance']['model'] != digest or
                            metadata['physics_contract']['implicit_drive'] != POLICY or
                            metadata['physics_backend'] != 'native-ttnn' or
                            metadata['physics_cpu_fallback'] is not False):
                            raise ValueError('Checkpoint native coupled physics provenance changed')
                        velocity = archive['physics.qvel'].astype('float64')
                        torque = archive['physics.qfrc_actuator'].astype('float64')[spec['dofs']]
                        speed_excess = max(0., float(np.max(abs(velocity[dofs])-limits)))
                        torque_excess = max(0., float(np.max(abs(torque)-spec['maximum'])))
                        finite = bool(np.isfinite(velocity).all() and np.isfinite(torque).all())
                        name = f'control-{control}.npz'
                        (directory/name).write_bytes(content)
                        rows.append({'control': control, 'physics_steps': metadata['physics_steps'],
                                     'file': name, 'sha256': hashlib.sha256(content).hexdigest(),
                                     'max_arm_motor_torque_Nm': float(np.max(abs(torque))),
                                     'torque_excess_Nm': torque_excess,
                                     'speed_excess_rad_s': speed_excess,
                                     'passed': finite and torque_excess < 2e-6 and speed_excess < 5e-6})
                        last = control
                        report.update(updated_at=now(), samples=rows,
                                      sampled_bounds_passed=all(r['passed'] for r in rows),
                                      first_control=rows[0]['control'], last_control=last)
                        write_json(path, report)
            status = read_json(source/'status.json', {})
            # A status alone cannot stop an observation of a live worker.
            try:
                command = Path(f'/proc/{pid}/cmdline').read_bytes()
                live = b'tt_isaac.decplm_rollout' in command and identifier.encode() in command
            except FileNotFoundError:
                live = False
            if not live:
                report['state'] = 'recorded'
                report['source_terminal_state'] = status.get('state')
                expected = set(range(1, int(status.get('controls', 0))+1))
                recorded = {r['control'] for r in rows}
                report['missing_controls'] = sorted(expected-recorded)
                report['all_control_boundaries_recorded'] = bool(expected) and recorded == expected
                break
            time.sleep(.1)
    except BaseException as error:
        report.update(state='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        report['updated_at'] = now()
        write_json(path, report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    result = watch(args.run)
    print(json.dumps({k: v for k, v in result.items() if k != 'samples'}))
