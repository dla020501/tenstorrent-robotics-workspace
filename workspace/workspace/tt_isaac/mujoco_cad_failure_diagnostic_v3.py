"""Reproduce the v3 failure and compare original C contacts with force slots.

An explanatory diagnostic, never a replacement trajectory or native pass.
"""
from pathlib import Path
import numpy as np
from .storage import ROOT, DATA, read_json, write_json, now
from .decplm_parameter_world import digest


def run():
    import mujoco
    if mujoco.__version__ != '3.3.2':
        raise ValueError('Pinned independent C required')
    root = DATA / 'decplm'
    folder = root / 'mujoco-adaptive/cad-connected-v3'
    path = folder / 'failure-diagnostic.json'
    if path.exists():
        raise FileExistsError('Preserve failure diagnostic')
    n = read_json(folder / 'native.json')
    if n['state'] != 'failed' or n['last_attempt']['index'] != 55:
        raise ValueError('Original preserved CAD continuation failure required')
    inputs = [folder / 'native.json', folder / 'continuation-0-054.npz',
              folder / 'continuation-0-055.npz', folder / 'continuation-0.npz']
    with np.load(inputs[1]) as a:
        before = {key: a[key].copy() for key in ('qpos', 'qvel')}
    with np.load(inputs[2]) as a:
        actual = {key: a[key].copy() for key in a.files}
    with np.load(inputs[3]) as a:
        ctrl = a['initial_ctrl'].copy()
    schema_file = root / 'mujoco-adaptive/cbox-scene-v1/schema-expanded.json'
    template = root / 'mujoco-adaptive/cbox-scene-v1/initial-expanded.npz'
    schema = read_json(schema_file)
    with np.load(template) as a:
        pairs = a[str(schema['names']['contact.geom'])].copy()
    model_file = root / 'scene-mjx.mjb'
    m = mujoco.MjModel.from_binary_path(str(model_file))
    d = mujoco.MjData(m)
    for key, value in dict(**before, ctrl=ctrl).items():
        getattr(d, key)[:] = value
    mujoco.mj_step(m, d)
    errors = {key: float(abs(actual[key] - getattr(d, key)).max()) for key in ('qpos', 'qvel', 'qacc')}
    # Native detector parameters and actual device geometry, with full expanded
    # slot addresses. Inactive-frame differences alone do not imply a force bug.
    m.geom_size[:] = m.geom_size.astype('float32').astype('float64')
    d.geom_xpos[:] = actual['geom_xpos']
    d.geom_xmat[:] = actual['geom_xmat'].reshape(-1, 9)
    mujoco.mj_collision(m, d)
    slots, used = {}, {}
    for index, pair in enumerate(pairs):
        slots.setdefault(tuple(map(int, pair)), []).append(index)
    distances = np.ones(12495, dtype='float32')
    frames = np.broadcast_to(np.eye(3, dtype='float32'), (12495, 3, 3)).copy()
    for contact in d.contact:
        key = tuple(map(int, contact.geom))
        offset = used.get(key, 0)
        index = slots[key][offset]
        used[key] = offset + 1
        distances[index], frames[index] = contact.dist, contact.frame.reshape(3, 3)
    groups = []
    for identifier in ('g20', 'g91', 'g113'):
        g = next(g for g in schema['groups'] if g['id'] == identifier)
        start, stop = g['contact_start'], g['contact_stop']
        force = actual['efc_force'][36 + start * 3:36 + stop * 3].reshape(-1, 3)
        active = np.flatnonzero(abs(force).max(axis=1) > 1e-5)
        groups.append(dict(group=identifier, original_c_contacts=int(np.sum(distances[start:stop] < 1)),
            native_nonzero_force_slots=len(active),
            force_slots=[dict(slot=int(i), geom=pairs[start+i].tolist(), max_force=float(abs(force[i]).max()),
                              original_c_distance=float(distances[start+i])) for i in active],
            full_frame_error=float(abs(actual['contact.frame'][start:stop] - frames[start:stop]).max())))
    sources = [Path(__file__), schema_file, template, model_file,
        ROOT / '.venv-mjx/lib/python3.12/site-packages/mujoco/libmujoco.so.3.3.2']
    result = dict(diagnostic_verified=True, same_input_errors=errors, groups=groups,
        inputs_sha256={str(p): digest(p) for p in inputs}, sources_sha256={str(p): digest(p) for p in sources},
        candidate='Exact-C mesh providers pass the former failure input; current one-step and long-trajectory errors are reported separately. CPU state-rounding sensitivity is a separate diagnostic, not a new bound or proof of cause.',
        connected_physics_verified=False, task_success=False, checked_at=now())
    write_json(path, result)
    print('CAD_FAILURE_DIAGNOSTIC', errors, [(g['group'], g['original_c_contacts'], g['native_nonzero_force_slots']) for g in groups], flush=True)
    return result


if __name__ == '__main__':
    run()
