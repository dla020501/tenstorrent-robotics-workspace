"""Read-only task evidence audit of complete, actually recorded NPU trajectories.

Independent C kinematics recomputes all eight payload corners from saved qpos.
Forces are recorded native solver observations, not an independent force solve.
This module never opens an NPU or modifies a physical state/checkpoint.
"""
import argparse
import ast
import hashlib
import itertools
import json
import re
from pathlib import Path

import numpy as np

from .decplm_task_metrics import SUCCESS_CONTRACT
from .storage import DATA, now, read_json, write_json

SUCCESS_FIELDS = ('pinch_success', 'lift_success', 'move_success', 'task_success')


def segments(directory, identifier, seen=None):
    """Require every control, including the unchanged prefix of resumed runs."""
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}', identifier):
        raise ValueError('Invalid trajectory ID')
    seen = set() if seen is None else seen
    if identifier in seen:
        raise ValueError('Cyclic trajectory ancestry')
    seen.add(identifier)
    path = Path(directory)/'rollouts'/identifier
    status = read_json(path/'status.json', {})
    if status.get('state') not in {'failed', 'finished', 'terminated', 'cancelled'}:
        raise ValueError('Audit requires a stopped trajectory with complete saved state')
    if status.get('success_contract') != SUCCESS_CONTRACT:
        raise ValueError('Historical root-height evidence requires a separate migration audit')
    with np.load(path/'checkpoint.npz', allow_pickle=False) as archive:
        metadata = json.loads(archive['metadata'].tobytes())
    if metadata['source_run'] != identifier or metadata['control'] != status['controls']:
        raise ValueError('Final checkpoint and trajectory counters disagree')
    if metadata.get('provenance', {}).get('model') != hashlib.sha256((Path(directory)/'scene-mjx.mjb').read_bytes()).hexdigest():
        raise ValueError('Saved trajectory used a different physical model')
    if metadata.get('policy_override')!=status.get('policy_override'):
        raise ValueError('Saved trajectory and report upper policies disagree')
    if metadata.get('physics_profile','nominal')!=status.get('execution_configuration',{}).get('physics_profile','nominal'):
        raise ValueError('Saved trajectory and report physical property profiles disagree')
    records = {}
    for line in (path/'worker.log').read_text().splitlines():
        if not line.startswith('CONTROL '):
            continue
        row = ast.literal_eval(line[len('CONTROL '):])
        control = row['control']
        if control in records:
            raise ValueError('Repeated control in native worker log')
        records[control] = row
    with np.load(path/'states.npz', allow_pickle=False) as archive:
        controls, qpos, qvel = (archive[key].copy() for key in ('controls', 'qpos', 'qvel'))
    start = status.get('resumed_at_control', 0)
    expected = np.arange(start+1, status['controls']+1)
    if not np.array_equal(controls, expected) or set(records) != set(expected):
        raise ValueError('Missing or overlapping recorded controls')
    if len(qpos) != len(controls) or len(qvel) != len(controls):
        raise ValueError('Saved physical state and control records disagree')
    chain = []
    if status.get('resumed_from'):
        chain = segments(directory, status['resumed_from'], seen)
        previous = chain[-1]
        if previous['status']['controls'] != start:
            raise ValueError('Resume prefix is not the recorded parent boundary')
        if previous['metadata'].get('physics_profile','nominal')!=metadata.get('physics_profile','nominal'):
            raise ValueError('Resume changed physical property/event profile')
        for field in ('physics_contract', 'origin_xy', 'success_contract', 'provenance','policy_override',
                      'property_source_identity','startup_properties'):
            if previous['metadata'].get(field) != metadata.get(field):
                raise ValueError('Resume changed '+field)
    elif start:
        raise ValueError('Resume prefix is missing')
    chain.append({'id': identifier, 'status': status, 'metadata': metadata,
                  'records': [records[int(c)] for c in controls], 'qpos': qpos, 'qvel': qvel})
    return chain


def audit_samples(model, rows, qpos, qvel, origin_xy, speed_limits=False):
    """Recompute geometry and task predicates; do not trust claimed success."""
    import mujoco
    geom = model.geom('payload_box').id
    if int(model.geom_type[geom]) != 6:
        raise ValueError('Original payload collision box is required')
    data = mujoco.MjData(model)
    corners = np.asarray(list(itertools.product((-1., 1.), repeat=3)))*model.geom_size[geom]
    body = int(model.geom_bodyid[geom])
    origin_xy = np.asarray(origin_xy, dtype=float)
    success = dict.fromkeys(SUCCESS_FIELDS, False)
    hold = 0
    maxima = dict(height_record_error_m=0., center_record_error_m=0.,
                  hold_record_error_s=0., speed_limit_excess_rad_s=0.)
    minimum = float('inf')
    max_hold = 0
    events = {}
    retention_events = {}
    failures = []
    if speed_limits:
        from .jax_velocity_limits import source_limits
        dofs, limits, _ = source_limits(model)
    if len(rows) != len(qpos) or len(rows) != len(qvel) or not len(rows):
        raise ValueError('Nonempty matching trajectory samples are required')
    for control, (row, position, velocity) in enumerate(zip(rows, qpos, qvel), 1):
        if row['control'] != control:
            raise ValueError('Task continuity requires all consecutive controls from 1')
        if not np.isfinite(position).all() or not np.isfinite(velocity).all():
            raise ValueError('Non-finite recorded physical state')
        data.qpos[:] = position
        # Independent geometry query only: no CPU integration, policy or force
        # output is fed back into a runtime world.
        mujoco.mj_kinematics(model, data)
        center = data.geom_xpos[geom].copy()
        rotation = data.geom_xmat[geom].reshape(3, 3)
        bottom = float((corners@rotation.T+center)[:, 2].min())
        minimum = min(minimum, bottom)
        maxima['height_record_error_m'] = max(maxima['height_record_error_m'], abs(bottom-row['box_bottom_height']))
        maxima['center_record_error_m'] = max(maxima['center_record_error_m'], float(np.max(abs(center[:2]-row['box_xy']))))
        force = np.asarray(row['pad_box_force_newtons'], dtype=float)
        if force.shape != (2,) or not np.isfinite(force).all():
            raise ValueError('Invalid recorded native pad forces')
        pinch = bool(np.all(force >= .1))
        hold = hold+1 if pinch and bottom > .08 else 0
        max_hold = max(max_hold, hold)
        maxima['hold_record_error_s'] = max(maxima['hold_record_error_s'], abs(hold*.02-row['lift_hold_seconds']))
        command = np.asarray(row['planar_world_command'], dtype=float)
        if command.shape != (2,) or not np.isfinite(command).all():
            raise ValueError('Invalid recorded world command')
        speed = float(np.linalg.norm(command))
        projection = float((center[:2]-origin_xy)@command/speed) if speed > 1e-8 else 0.
        predicates = {'pinch_success': pinch, 'lift_success': hold >= 25,
                      'move_success': bool(hold >= 25 and speed > 1e-8 and projection >= .1)}
        for key, value in predicates.items():
            if value and not success[key]:
                events[key] = {'control': control, 'simulation_seconds': control*.02,
                               'lowest_corner_m': bottom, 'hold_seconds': hold*.02,
                               'commanded_projection_m': projection, 'native_pad_forces_newtons': force.tolist()}
            success[key] |= value
        success['task_success'] = success['lift_success'] and success['move_success']
        if success['lift_success']:
            lost={'first_lift_support_loss':not (pinch and bottom>.08),
                  'first_return_below_lift_threshold':bottom<=.08,
                  'first_return_to_ground_plane':bottom<=0.}
            for name,occurred in lost.items():
                if occurred and name not in retention_events:
                    retention_events[name]={'control':control,'simulation_seconds':control*.02,
                                            'lowest_corner_m':bottom,
                                            'native_pad_forces_newtons':force.tolist()}
        if speed_limits:
            maxima['speed_limit_excess_rad_s'] = max(maxima['speed_limit_excess_rad_s'], float(np.max(abs(velocity[dofs])-limits)))
        if abs(float(row['simulation_seconds'])-control*.02) > 1e-6:
            failures.append(f'Physical time disagrees at control {control}')
        if control < len(rows) and (row['terminated'] or row['truncated']):
            failures.append(f'Episode continued after termination at control {control}')
    if maxima['height_record_error_m'] > 1e-5 or maxima['center_record_error_m'] > 1e-5:
        failures.append('Native geometry record disagrees with independent saved-pose geometry')
    if maxima['hold_record_error_s'] > 1e-6:
        failures.append('Lift continuity timer disagrees with the recorded physical trajectory')
    if speed_limits and maxima['speed_limit_excess_rad_s'] > 5e-6:
        failures.append('Recorded control-boundary joint speed exceeds the authored bound')
    return {'passed': not failures, 'failures': failures, 'controls': len(rows),
            **success, 'first_events': events, 'maximum_hold_seconds': max_hold*.02,
            'retention_events':retention_events,'final_lift_supported':bool(pinch and bottom>.08),
            'lift_retained_to_episode_end':bool(success['lift_success'] and 'first_lift_support_loss' not in retention_events),
            'minimum_lowest_corner_m': minimum, 'max_errors': maxima,
            'final_body_origin_height_m': float(data.xpos[body, 2]),
            'final_lowest_corner_m': bottom}


def run(directory, identifier):
    import mujoco
    directory = Path(directory)
    chain = segments(directory, identifier)
    model = mujoco.MjModel.from_binary_path(str(directory/'scene-mjx.mjb'))
    rows = [row for part in chain for row in part['records']]
    qpos = np.concatenate([part['qpos'] for part in chain])
    qvel = np.concatenate([part['qvel'] for part in chain])
    metadata = chain[-1]['metadata']
    limited = metadata['physics_contract'].get('joint_speed_limits', 'none') != 'none'
    result = audit_samples(model, rows, qpos, qvel, metadata['origin_xy'], limited)
    for key in SUCCESS_FIELDS:
        if result[key] != chain[-1]['status'][key]:
            result['failures'].append('Reported '+key+' disagrees with full trajectory evidence')
    result.update(passed=not result['failures'], source_run=identifier,
                  ancestry=[part['id'] for part in chain], checked_at=now(),
                  success_contract=SUCCESS_CONTRACT, joint_speed_limits_checked=limited,
                  physics_contract=metadata['physics_contract'],
                  policy_override=metadata.get('policy_override'),
                  physics_profile=metadata.get('physics_profile','nominal'),
                  scope='Independent C geometry at every saved control; continuity from control 1 across resumes; native force observations; no independent force solve or Isaac/PhysX equivalence claim',
                  speed_check_scope='Control boundaries only; not every physics substep')
    write_json(directory/'rollouts'/identifier/'trajectory-audit.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    result = run(DATA/'decplm', args.run)
    print(json.dumps(result, ensure_ascii=False))
    raise SystemExit(0 if result['passed'] else 1)
