"""Independently audit a frozen prefix of the actual live original task.

No state injection, hardware access or full-evaluation success credit. Complete
evaluation remains the responsibility of the stopped full-trajectory audit.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from .decplm_trajectory_audit import audit_samples


def run(identifier):
    import mujoco
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',identifier):raise ValueError('Invalid native task ID')
    root=DATA/'decplm';directory=root/'rollouts'/identifier;status=read_json(directory/'status.json',{})
    pid=status.get('pid');control=int(status.get('controls',0))
    command=Path(f'/proc/{pid}/cmdline')
    if not command.exists() or b'tt_isaac.decplm_rollout' not in command.read_bytes() or identifier.encode() not in command.read_bytes():
        raise ValueError('Live prefix audit requires the actual confirmed-live native worker')
    if control<1:raise ValueError('Require actual completed control boundaries')
    rows=[];positions=[];velocities=[];metadata=None
    for index in range(1,control+1):
        path=directory/f'boundaries/control-{index}.npz'
        with np.load(path,allow_pickle=False) as archive:
            saved=json.loads(archive['metadata'].tobytes())
            if (saved.get('source_run')!=identifier or saved['control']!=index or saved['physics_steps']!=4*index
                    or saved.get('physics_backend')!='native-ttnn' or saved.get('physics_cpu_fallback') is not False
                    or saved['provenance']['model']!=digest(root/'scene-mjx.mjb')):
                raise ValueError('Live native checkpoint identity changed')
            if metadata is not None and any(saved.get(k)!=metadata.get(k) for k in
                    ('origin_xy','policy_override','physics_profile','property_source_identity','startup_properties')):
                raise ValueError('Live checkpoint task/property/policy identity changed')
            metadata=saved;rows.append(saved['last']);positions.append(archive['physics.qpos'].copy());velocities.append(archive['physics.qvel'].copy())
    model_path=directory/'startup-properties.mjb'
    if not model_path.exists():model_path=root/'scene-mjx.mjb'
    model=mujoco.MjModel.from_binary_path(str(model_path))
    result=audit_samples(model,rows,np.stack(positions),np.stack(velocities),metadata['origin_xy'],
        metadata['physics_contract'].get('joint_speed_limits','none')!='none')
    observed={key:result.pop(key) for key in ('pinch_success','lift_success','move_success','task_success')}
    result.update(source_run=identifier,first_control=1,last_control=control,
        observed_task_predicates=observed,full_evaluation_verified=False,
        maximum_lift_hold_seconds=result['maximum_hold_seconds'],checked_at=now(),
        scope='Read-only independent C geometry/timers/speed checks on all recorded live prefix boundaries; actual native force observations; no complete evaluation or independent force-solve credit')
    write_json(directory/'live-lift-window-audit.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);args=parser.parse_args();run(args.run)
