"""Offline CPU checks of native contact/solver evidence at a failed task step."""
import argparse
import itertools
import os

import numpy as np

from .storage import DATA, now, read_json, write_json


def manifold_error(actual, expected, slots):
    errors = np.zeros(3)
    matching = True
    for begin in range(0, len(actual[0]), slots):
        ai = np.flatnonzero(actual[0][begin:begin+slots] < .001)+begin
        bi = np.flatnonzero(expected[0][begin:begin+slots] < .001)+begin
        if len(ai) != len(bi):
            matching = False
            continue
        if not len(ai):
            continue
        distances = np.linalg.norm(actual[1][ai, None]-expected[1][None, bi], axis=-1)
        permutation = min(itertools.permutations(range(len(bi))), key=lambda p: max(distances[j, k] for j, k in enumerate(p)))
        ids = bi[list(permutation)]
        errors = np.maximum(errors, [np.max(abs(a[ai]-b[ids])) for a, b in zip(actual, expected)])
    distance_error = float(np.max(abs(actual[0]-expected[0])))
    return {'passed': bool(matching and distance_error < 1e-4 and errors.max() < 1e-4),
            'contact_counts_match': matching, 'all_distance_max_error_m': distance_error,
            'active_manifold_max_errors': errors.tolist()}


def run(identifier):
    os.environ['JAX_PLATFORMS'] = 'cpu'
    import jax
    import jax.numpy as jp
    import mujoco
    from mujoco import mjx
    from mujoco.mjx._src import collision_driver as driver
    from .convex_geometry import rebuild_convex_geometry
    from .jax_manifold import unique_contacts
    from .decplm_broadphase import metadata
    from .decplm_compact import subset_state
    from .jax_newton import iteration
    root = DATA/'decplm'
    directory = root/'failure-probe'/identifier
    native = read_json(directory/'native.json')
    if native.get('state') != 'recorded':
        raise ValueError('Native failure diagnostic must have finished')
    model_c = mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'))
    query = mujoco.MjData(model_c)
    model, _ = rebuild_convex_geometry(mjx.put_model(model_c))
    state = mjx.make_data(model_c)
    contact, groups, _ = metadata(model, state)
    state = state.replace(contact=contact)
    contract = read_json(root/'compact/contract.json')
    compact, _, _ = subset_state(state, [g for g in groups if g['id'] in contract['groups']])
    entries = list(driver._geom_groups(model).items())
    collision_functions = {}
    def make_collision(key, pairs):
        collision = driver._COLLISION_FUNC[key.types]
        geom = jp.asarray(np.asarray(pairs, dtype='int32')[:, :2])
        def function(position, rotation):
            result = collision(model, state.replace(geom_xpos=position, geom_xmat=rotation), key, geom)
            if collision.ncon > 1 and (7 in key.types or tuple(map(int, key.types)) == (6, 6)):
                result = unique_contacts(*result, slots_per_pair=collision.ncon)
            return result
        return jax.jit(function, backend='cpu')
    def newton(*values):
        acc, mass, smooth, free, friction, jac, weight, target = values
        return iteration(model, compact.replace(qM=mass, qfrc_smooth=smooth, qacc_smooth=free,
                         contact=compact.contact.replace(friction=friction), efc_J=jac, efc_D=weight, efc_aref=target), acc)
    newton = jax.jit(newton, backend='cpu')
    report = {'state': 'running', 'source_run': identifier, 'pid': os.getpid(), 'steps': [],
              'task_success': False, 'scope': 'Offline CPU comparison at every actual native substep; no runtime fallback or force/state substitution'}
    path = directory/'reference.json'
    write_json(path, report)
    for step in native['steps']:
        saved = np.load(directory/step['file'])
        item = {'step': step['step'], 'narrowphases': [], 'independent_c_pairs': []}
        for group in step['active_groups']:
            number = int(group[1:])
            key, pairs = entries[number]
            if group not in collision_functions:
                collision_functions[group] = make_collision(key, pairs)
            expected = [np.asarray(x) for x in collision_functions[group](saved['geom_xpos'], saved['geom_xmat'])]
            np.savez(directory/f'reference-{step["step"]}-{group}.npz',
                     **{str(i): value for i, value in enumerate(expected)})
            actual = [saved[f'contact.{group}.{i}'] for i in range(3)]
            slots = driver._COLLISION_FUNC[key.types].ncon
            result = {'group': group, **manifold_error(actual, expected, slots)}
            item['narrowphases'].append(result)
            print('ACTUAL_NARROWPHASE', step['step'], result, flush=True)
            query.geom_xpos[:] = saved['geom_xpos']
            query.geom_xmat[:] = saved['geom_xmat'].reshape(-1, 9)
            for index, pair in enumerate(np.asarray(pairs, dtype='int32')[:, :2]):
                distance = float(np.min(actual[0][index*slots:(index+1)*slots]))
                if distance < .001:
                    signed = float(mujoco.mj_geomDistance(model_c, query, int(pair[0]), int(pair[1]), 1., None))
                    item['independent_c_pairs'].append({'group': group, 'geoms': pair.tolist(),
                        'native_distance_m': distance, 'c_distance_m': signed,
                        'scope': 'Signed distance diagnostic; C/SAT manifold and depth conventions may differ'})
        values = [saved['newton.input.'+str(i)] for i in range(8)]
        cpu = [np.asarray(x) for x in newton(*values)]
        actual = [saved['newton.output.'+str(i)] for i in range(6)]
        matches = [bool(np.allclose(a, b, rtol=1e-4, atol=1e-2)) for a, b in zip(actual[:3], cpu[:3])]
        mass, smooth = values[1].astype('float64'), values[2].astype('float64')
        inertial = mass@actual[0].astype('float64')
        residual = inertial-smooth-actual[2]
        balance = float(np.linalg.norm(residual)/max(1., np.linalg.norm(inertial), np.linalg.norm(smooth), np.linalg.norm(actual[2])))
        item['newton'] = {'last_iteration_arrays_match': matches,
                         'max_errors_qacc_force_qfrc': [float(np.max(abs(a-b))) for a, b in zip(actual[:3], cpu[:3])],
                         'native_gradient_norm': float(actual[5]), 'cpu_gradient_norm': float(cpu[5]),
                         'relative_force_balance_residual': balance,
                         'passed': bool(all(matches) and balance < 1e-4)}
        item['passed'] = all(x['passed'] for x in item['narrowphases']) and item['newton']['passed']
        report['steps'].append(item)
        write_json(path, report)
        print('ACTUAL_SOLVER', item['step'], item['newton'], flush=True)
    final = np.load(directory/'final-state.npz')
    # The source checkpoint's child is the independently recorded original run.
    children = [read_json(p) for p in (root/'rollouts').glob('*/status.json')]
    children = [c for c in children if c.get('resumed_from') == identifier and c.get('controls') == native['source_control']+1]
    report['trajectory_comparisons'] = []
    for child in children:
        with np.load(root/'rollouts'/child['id']/'checkpoint.npz') as archive:
            errors = {key: float(np.max(abs(final[key]-archive['physics.'+key]))) for key in ('qpos', 'qvel')}
        report['trajectory_comparisons'].append({'run': child['id'], 'max_errors': errors,
                                                'passed': max(errors.values()) < 1e-5})
    report.update(state='checked', passed=all(x['passed'] for x in report['steps']) and
                  all(x['passed'] for x in report['trajectory_comparisons']), checked_at=now())
    write_json(path, report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    import re
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}', args.run):
        parser.error('Invalid checkpoint ID')
    result = run(args.run)
    raise SystemExit(0 if result['passed'] else 1)
