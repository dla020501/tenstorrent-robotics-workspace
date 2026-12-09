"""Full CAD scene: saved contact states, four continuations and storage switches.

CPU references are prepared independently. They never correct native state.
"""
import argparse
import os
from pathlib import Path
import numpy as np

from .storage import ROOT, DATA, read_json, write_json, now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def directory():
    return DATA / 'decplm/mujoco-adaptive/acceleration-split-connected-v1'


def sources():
    from .mujoco_active_rows_connected import sources as parent_sources
    from .mujoco_acceleration_split_world import require
    require()
    folder=DATA/'decplm/mujoco-adaptive/preconstraint-pipeline-v1'
    paths=[Path(__file__),ROOT/'tt_isaac/mujoco_preconstraint_selector_v2.py',ROOT/'tt_isaac/mujoco_broadphase_fused_world.py',ROOT/'tt_isaac/mujoco_preconstraint_status.py',folder/'native.json',folder/'audit.json']
    broad=DATA/'decplm/mujoco-broadphase/fused-v1'
    paths += [ROOT/'tt_isaac/mujoco_newton_split_world.py',ROOT/'tt_isaac/mujoco_broadphase_fused_runtime.py',ROOT/'tt_isaac/mujoco_broadphase_fused_status.py',ROOT/'tt_isaac/kernels/mujoco_broadphase_math.h',ROOT/'tt_isaac/kernels/mujoco_broadphase_fused_reader.cpp']
    paths += [broad/name for name in ('reference.json','native.json','audit.json','metadata.npz')]
    split=DATA/'decplm/mujoco-adaptive/newton-split-v1'
    paths += [ROOT/'tt_isaac/mujoco_newton_split_runtime.py',ROOT/'tt_isaac/mujoco_newton_split_status.py',ROOT/'tt_isaac/mujoco_newton_direction_runtime.py']
    for name in ('reference.json','native-direction.json','audit-direction.json','export.json','native-v2.json','audit-v2.json'):
        paths.append(split/name)
    native=read_json(folder/'native.json')
    for name in ('native-direction.json','export.json','native-v2.json'):
        native['sources_sha256'].update(read_json(split/name)['sources_sha256'])
    gather=DATA/'decplm/mujoco-adaptive/preconstraint-gather-v1'
    paths += [ROOT/'tt_isaac/mujoco_preconstraint_gather_world.py',gather/'pipeline-audit.json']
    native['sources_sha256'].update(read_json(gather/'pipeline-audit.json')['sources_sha256'])
    accel=DATA/'decplm/mujoco-adaptive/acceleration-split-v1/audit.json'
    paths += [ROOT/'tt_isaac/mujoco_acceleration_split_world.py',accel]
    native['sources_sha256'].update(read_json(accel)['sources_sha256'])
    return {**parent_sources(),**native['sources_sha256'],**{str(p):digest(p) for p in paths}}


def prepare():
    import mujoco
    from .mujoco_cad_coverage import SEEDS
    if mujoco.__version__ != '3.3.2':
        raise ValueError('Independent pinned original C required')
    hashes = sources()
    folder = directory()
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'contract.json').exists():
        raise FileExistsError('Preserve CAD connected reference')
    model = mujoco.MjModel.from_binary_path(str(DATA / 'decplm/scene-mjx.mjb'))
    if (model.nbody, model.ngeom, model.nq, model.nv, model.nu) != (54, 118, 57, 54, 36):
        raise ValueError('Complete original model required')
    cases, trajectories, recorded = [], [], {}

    def initial_from_file(path):
        recorded[str(path)] = digest(path)
        with np.load(path) as a:
            return dict(qpos=a['before_qpos'].astype('float32'), qvel=a['before_qvel'].astype('float32'),
                        ctrl=a['after_ctrl'].astype('float32'))

    def reference(initial, steps, name):
        data = mujoco.MjData(model)
        for key, value in initial.items():
            getattr(data, key)[:] = value
        values = {key: [] for key in ('qpos', 'qvel', 'qacc')}
        for _ in range(steps):
            mujoco.mj_step(model, data)
            for key in values:
                values[key].append(getattr(data, key).copy())
        np.savez(folder / name, **{key: np.asarray(value) for key, value in values.items()},
                 **{'initial_' + key: value for key, value in initial.items()})

    old = DATA / 'decplm/mujoco-adaptive/nativeccd-ground-connected-v1'
    previous = read_json(old / 'contract.json')
    for spec in previous['cases']:
        path = old / spec['file']
        recorded[str(path)] = digest(path)
        with np.load(path) as a:
            initial = {key: a['initial_' + key].astype('float32') for key in ('qpos', 'qvel', 'ctrl')}
        name = f'reference-{len(cases)}.npz'
        reference(initial, 1, name)
        cases.append(dict(case=len(cases), kind='prior-contact-failure-regression', step=spec['step'], file=name))
    for step in (464, 532, 548, 776, 864, 1080, 1600, 2000):
        path = DATA / 'decplm/rollouts/mujoco-policy-box-8bc17d02b0524731/physics' / f'step-{step:05d}.npz'
        initial = initial_from_file(path)
        name = f'reference-{len(cases)}.npz'
        reference(initial, 1, name)
        cases.append(dict(case=len(cases), kind='actual-native-cad', step=step, file=name))
    failed = DATA / 'decplm/mujoco-adaptive/cad-connected-v2'
    path = failed / 'continuation-0-043.npz'
    recorded[str(path)] = digest(path)
    recorded[str(failed / 'continuation-0.npz')] = digest(failed / 'continuation-0.npz')
    with np.load(path) as a:
        initial = {key: a[key].astype('float32') for key in ('qpos', 'qvel')}
    with np.load(failed / 'continuation-0.npz') as a:
        initial['ctrl'] = a['initial_ctrl'].astype('float32')
    name = f'reference-{len(cases)}.npz'
    reference(initial, 1, name)
    cases.append(dict(case=len(cases), kind='observed-v2-cad-failure', step=45, file=name))
    failed_v3 = DATA / 'decplm/mujoco-adaptive/cad-connected-v3'
    path = failed_v3 / 'continuation-0-054.npz'
    recorded[str(path)] = digest(path)
    recorded[str(failed_v3 / 'continuation-0.npz')] = digest(failed_v3 / 'continuation-0.npz')
    with np.load(path) as a:
        initial = {key: a[key].astype('float32') for key in ('qpos', 'qvel')}
    with np.load(failed_v3 / 'continuation-0.npz') as a:
        initial['ctrl'] = a['initial_ctrl'].astype('float32')
    name = f'reference-{len(cases)}.npz'
    reference(initial, 1, name)
    cases.append(dict(case=len(cases), kind='observed-v3-cad-drift', step=56, file=name))
    failed_v4 = DATA / 'decplm/mujoco-adaptive/cad-connected-v4'
    path = failed_v4 / 'continuation-2-062.npz'
    recorded[str(path)] = digest(path)
    recorded[str(failed_v4 / 'continuation-2.npz')] = digest(failed_v4 / 'continuation-2.npz')
    with np.load(path) as a:
        initial = {key: a[key].astype('float32') for key in ('qpos', 'qvel')}
    with np.load(failed_v4 / 'continuation-2.npz') as a:
        initial['ctrl'] = a['initial_ctrl'].astype('float32')
    name = f'reference-{len(cases)}.npz'
    reference(initial, 1, name)
    cases.append(dict(case=len(cases), kind='observed-v4-third-cad-drift', step=64, file=name))
    failed_v5 = DATA / 'decplm/mujoco-adaptive/cad-connected-v5'
    path = failed_v5 / 'continuation-2-062.npz'
    recorded[str(path)] = digest(path)
    recorded[str(failed_v5 / 'continuation-2.npz')] = digest(failed_v5 / 'continuation-2.npz')
    with np.load(path) as a:
        initial = {key: a[key].astype('float32') for key in ('qpos', 'qvel')}
    with np.load(failed_v5 / 'continuation-2.npz') as a:
        initial['ctrl'] = a['initial_ctrl'].astype('float32')
    name = f'reference-{len(cases)}.npz'
    reference(initial, 1, name)
    cases.append(dict(case=len(cases), kind='observed-v5-third-cad-drift', step=64, file=name))
    path = DATA / 'decplm/initial.npz'
    recorded[str(path)] = digest(path)
    with np.load(path) as a:
        initial = {key: a[key].astype('float32') for key in ('qpos', 'qvel', 'ctrl')}
    reference(initial, 64, 'own-state-reference.npz')
    for label, step in SEEDS:
        path = DATA / 'decplm/rollouts/mujoco-policy-box-8bc17d02b0524731/physics' / f'step-{step:05d}.npz'
        initial = initial_from_file(path)
        name = f'continuation-{len(trajectories)}.npz'
        reference(initial, 64, name)
        trajectories.append(dict(seed=label, source_physics_step=step, file=name, steps=64))
    c = dict(passed=True, cases=cases, trajectories=trajectories, own_state_steps=64, forced_switch_steps=16,
        sources_sha256=hashes, recorded_sources_sha256=recorded,
        files_sha256={p.name: digest(p) for p in folder.glob('*.npz')},
        qpos_absolute_bound=1e-4, qvel_absolute_bound=1e-3, task_success=False,
        scope='Original full scene; 26 saved states, 64 initial own-state steps, four 64-step actual CAD continuations, 16 storage switches; held controls, not policy success',
        checked_at=now())
    write_json(folder / 'contract.json', c)
    print('CAD_CONNECTED_PREPARED', len(cases), len(trajectories), flush=True)
    return c


def checked():
    folder = directory()
    c = read_json(folder / 'contract.json', {})
    if (not c.get('passed') or c.get('sources_sha256') != sources() or len(c.get('cases', [])) != 26
        or len(c.get('trajectories', [])) != 4 or not closed(c.get('recorded_sources_sha256'))
        or not closed({str(folder / name): sha for name, sha in c.get('files_sha256', {}).items()})):
        raise ValueError('Current complete independent CAD connected reference required')
    return c


def native():
    from .mujoco_acceleration_split_world import MujocoAccelerationWorld as MujocoCADWorld
    from .decplm_rsl import native_physics_only
    from .decplm_replay_probe import BroadphaseOracle
    c = checked()
    folder = directory()
    path = folder / 'native.json'
    if path.exists():
        raise FileExistsError('Preserve connected physical attempt')
    report = dict(state='initializing', pid=os.getpid(), passed=False, cases=[], own_state=[], continuations=[],
        forced_switches=[], contract_sha256=digest(folder / 'contract.json'), physics_cpu_fallback=False,
        connected_physics_verified=False, task_success=False, started_at=now())
    write_json(path, report)
    world = None
    oracle = BroadphaseOracle(DATA / 'decplm')

    def reset(file):
        with np.load(folder / file) as a:
            reference = {key: a[key].copy() for key in a.files}
        world.reset(**{key: reference['initial_' + key] for key in ('qpos', 'qvel', 'ctrl')})
        return reference

    def execute(reference, index, filename, **identity):
        with native_physics_only():
            info = world.step()
        state = world.read(('qpos', 'qvel', 'qacc', 'geom_xpos', 'geom_xmat', 'efc_force', 'contact.frame'))
        raw = world.ttnn.to_torch(world.precision_advance.detector.state).numpy().copy().view('float64').ravel()
        state['private_f64_state'] = raw
        state['implicit_acceleration'] = world.ttnn.to_torch(world.stages['implicit'][0].output_slots[0]).numpy().copy()
        state['implicit_raw'] = world.ttnn.to_torch(world.stages['implicit'][0].detector.raw).numpy().copy().view('float64').ravel()
        np.testing.assert_array_equal(state['qpos'], raw[:57].astype('float32'))
        np.testing.assert_array_equal(state['qvel'], raw[57:111].astype('float32'))
        flags = [world.ttnn.to_torch(value).numpy().reshape(-1).copy() for value in world.last_broadphase]
        expected = oracle.evaluate(state['geom_xpos'], state['geom_xmat'])
        if world.last_pre is not None:
            for name,value in zip(('active_friction','active_jac','active_weight','active_target','active_force'),world.last_pre,strict=True):
                state[name]=world.ttnn.to_torch(value).numpy().copy()
            state['active_mapping']=world.ttnn.to_torch(world.selector.indices).numpy().ravel().copy()
            state['active_status']=world.ttnn.to_torch(world.selector.status).numpy().ravel().copy()
            state['active_dist']=world.ttnn.to_torch(world.get('contact.dist')).numpy().copy()
        np.savez_compressed(folder / filename, **state, pairs=flags[0], groups=flags[1])
        row = dict(**identity, index=index, info=info, output_file=filename, output_sha256=digest(folder / filename), passed=False,
                   errors={key: float(abs(state[key] - reference[key][index]).max()) for key in ('qpos', 'qvel')})
        report['last_attempt'] = row
        write_json(path, report)
        for actual, wanted in zip(flags, expected, strict=True):
            np.testing.assert_array_equal(actual, wanted)
        if state['efc_force'].shape != (37521,) or state['contact.frame'].shape != (12495, 3, 3):
            raise ValueError('Full force/contact observer rows required')
        if not all(np.isfinite(value).all() for value in state.values()):
            raise FloatingPointError('Nonfinite full CAD physics')
        if row['errors']['qpos'] >= c['qpos_absolute_bound'] or row['errors']['qvel'] >= c['qvel_absolute_bound']:
            raise AssertionError('Full CAD connected physics exceeds unchanged original bounds: ' + str(row))
        row.update(passed=True, all_original_broadphase_flags_exact=True, expanded_force_observation_shape_exact=True)
        return row

    try:
        world = MujocoCADWorld()
        report.update(state='running', runtime_initial=world.runtime_metadata())
        write_json(path, report)
        for case in c['cases']:
            reference = reset(case['file'])
            row = execute(reference, 0, f"actual-{case['case']}.npz", case=case['case'], step=case['step'])
            report['cases'].append(row)
            write_json(path, report)
            print('CAD_CONNECTED_SAVED', case['case'], row['errors'], flush=True)
        reference = reset('own-state-reference.npz')
        for index in range(64):
            row = execute(reference, index, f'own-state-{index:03d}.npz')
            report['own_state'].append(row)
            write_json(path, report)
            if index % 8 == 0:
                print('CAD_CONNECTED_OWN', index, row['errors'], flush=True)
        for seed, trajectory in enumerate(c['trajectories']):
            reference = reset(trajectory['file'])
            for index in range(64):
                row = execute(reference, index, f'continuation-{seed}-{index:03d}.npz', seed=seed)
                report['continuations'].append(row)
                write_json(path, report)
                if index % 8 == 0:
                    print('CAD_CONNECTED_CONTINUATION', seed, index, row['errors'], flush=True)
        reference = reset('own-state-reference.npz')
        for index in range(16):
            world.force_full = bool(index % 2)
            world.force_original_newton = bool(index % 2)
            row = execute(reference, index, f'forced-switch-{index:03d}.npz')
            expected = ('full', 37521) if world.force_full else ('ground', 246)
            if (row['info']['contact_storage'], row['info']['constraint_rows']) != expected:
                raise ValueError('Expected complete full/ground solver switch')
            report['forced_switches'].append(row)
            write_json(path, report)
        world.force_full = False
        report.update(state='checked', passed=True, connected_physics_verified=True, runtime=world.runtime_metadata())
    except BaseException as error:
        report.update(state='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        if world is not None:
            world.close()
        write_json(path, {**report, 'checked_at': now()})
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('prepare', 'native'))
    args = parser.parse_args()
    {'prepare': prepare, 'native': native}[args.mode]()
