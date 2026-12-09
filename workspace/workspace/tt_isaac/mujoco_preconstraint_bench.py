"""Matched initial/loaded-CAD timing, gated by complete independent physics proof."""
import argparse
import os
from pathlib import Path
import time
import numpy as np
from .storage import ROOT, DATA, read_json, write_json, now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_performance import summary

ORDER = ['original', 'packed', 'packed', 'original', 'original', 'packed']


def directory():
    return DATA / 'decplm/mujoco-adaptive/preconstraint-timing-v1'


def sources():
    from .mujoco_preconstraint_connected_status_v2 import status
    folder = DATA / 'decplm/mujoco-adaptive/preconstraint-connected-v2'
    if not status(folder)['connected_physics_verified']:
        raise ValueError('Full 362-step native proof and independent C audit required before timing')
    c = read_json(folder / 'contract.json')
    paths = [Path(__file__), ROOT / 'tt_isaac/mujoco_preconstraint_connected_status_v2.py',
        ROOT / 'tt_isaac/mujoco_preconstraint_connected_audit_v2.py', ROOT / 'tt_isaac/mujoco_performance.py',
        folder / 'contract.json', folder / 'native.json', folder / 'audit.json']
    return {**c['sources_sha256'], **{str(path): digest(path) for path in paths}}


def prepare():
    hashes = sources()
    folder = directory()
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'contract.json').exists():
        raise FileExistsError('Preserve matched CAD timing contract')
    source = DATA / 'decplm/mujoco-adaptive/preconstraint-connected-v2'
    workloads = []
    for label, name in [('initial-ground', 'own-state-reference.npz'), ('actual-cad-g26', 'continuation-0.npz')]:
        with np.load(source / name) as a:
            values = {key: a['initial_' + key].copy() for key in ('qpos', 'qvel', 'ctrl')}
        np.savez(folder / (label + '-initial.npz'), **values)
        workloads.append(dict(name=label, initial_file=label + '-initial.npz', reference_file=str(source / name),
            reference_sha256=digest(source / name)))
    c = dict(passed=True, order=ORDER, workloads=workloads, warmup_steps=4, steps_per_trial=32,
        native_trials_per_workload=6, cpu_trials_per_workload=3, batch_size=1,
        verified_world='preconstraint-connected-v2', verified_physics_steps=362,
        sources_sha256=hashes, files_sha256={p.name: digest(p) for p in folder.glob('*.npz')},
        qpos_absolute_bound=1e-4, qvel_absolute_bound=1e-3, full_solver_rows=37521,
        ground_solver_rows=246, full_observer_rows=37521, model_dofs=54, model_geometries=118,
        scope='Two complete original-scene held-control windows; ABBAAB original/packed; identical outer dispatch; setup/reset/warmup/policy/render/readback/I/O excluded, final device synchronization included',
        task_success=False, checked_at=now())
    write_json(folder / 'contract.json', c)
    return c


def checked():
    c = read_json(directory() / 'contract.json', {})
    if (not c.get('passed') or c.get('sources_sha256') != sources() or c.get('order') != ORDER
        or not closed({str(directory() / name): sha for name, sha in c.get('files_sha256', {}).items()})
        or not all(closed({row['reference_file']: row['reference_sha256']}) for row in c.get('workloads', []))):
        raise ValueError('Complete source-closed matched CAD timing contract required')
    return c


def cpu():
    import mujoco
    if mujoco.__version__ != '3.3.2':
        raise ValueError('Pinned independent original C required')
    c = checked()
    folder = directory()
    if (folder / 'cpu.json').exists():
        raise FileExistsError('Preserve CPU timing')
    model = mujoco.MjModel.from_binary_path(str(DATA / 'decplm/scene-mjx.mjb'))
    rows = []
    for workload in c['workloads']:
        with np.load(folder / workload['initial_file']) as a:
            initial = {key: a[key].copy() for key in a.files}
        with np.load(workload['reference_file']) as a:
            expected = {key: a[key][35].copy() for key in ('qpos', 'qvel')}
        durations = []
        for _ in range(c['cpu_trials_per_workload']):
            data = mujoco.MjData(model)
            for key, value in initial.items():
                getattr(data, key)[:] = value
            for _ in range(c['warmup_steps']):
                mujoco.mj_step(model, data)
            start = time.perf_counter()
            for _ in range(c['steps_per_trial']):
                mujoco.mj_step(model, data)
            durations.append(time.perf_counter() - start)
            for key, value in expected.items():
                np.testing.assert_array_equal(getattr(data, key), value)
        file = workload['name'] + '-cpu-final.npz'
        np.savez(folder / file, qpos=data.qpos, qvel=data.qvel)
        rows.append(dict(workload=workload['name'], timing=summary(durations, 32),
                         file=file, output_sha256=digest(folder / file)))
    report = dict(passed=True, contract_sha256=digest(folder / 'contract.json'), workloads=rows, task_success=False, checked_at=now())
    write_json(folder / 'cpu.json', report)
    return report


def native():
    from .mujoco_preconstraint_world_v2 import MujocoPreconstraintWorld as MujocoCADWorld
    from .decplm_rsl import native_physics_only
    c = checked()
    folder = directory()
    cr = read_json(folder / 'cpu.json', {})
    if (not cr.get('passed') or cr.get('contract_sha256') != digest(folder / 'contract.json')
        or not all(closed({str(folder / row['file']): row['output_sha256']}) for row in cr.get('workloads', []))
        or [r['workload'] for r in cr.get('workloads', [])] != [w['name'] for w in c['workloads']]):
        raise ValueError('Matching independent CPU timing and final states required')
    path = folder / 'native.json'
    if path.exists():
        raise FileExistsError('Preserve matched native CAD timing')
    os.environ['TT_VISIBLE_DEVICES'] = '0'
    report = dict(state='initializing', pid=os.getpid(), passed=False, trials=[], workloads=[],
        contract_sha256=digest(folder / 'contract.json'), cpu_sha256=digest(folder / 'cpu.json'),
        physics_cpu_fallback=False, speedup_verified=False, task_success=False, started_at=now())
    write_json(path, report)
    world = None
    start = time.perf_counter()
    try:
        world = MujocoCADWorld()
        report.update(state='running', startup_seconds=time.perf_counter() - start)
        write_json(path, report)
        for workload, cpu_row in zip(c['workloads'], cr['workloads'], strict=True):
            with np.load(folder / workload['initial_file']) as a:
                initial = {key: a[key].copy() for key in a.files}
            with np.load(folder / cpu_row['file']) as a:
                expected = {key: a[key].copy() for key in a.files}
            for sequence, mode in enumerate(ORDER):
                world.reset(**initial)
                world.force_full = False
                world.force_original_newton = mode == 'original'
                with native_physics_only():
                    for _ in range(c['warmup_steps']):
                        world.step()
                world.ttnn.synchronize_device(world.device)
                infos = []
                start = time.perf_counter()
                with native_physics_only():
                    for _ in range(c['steps_per_trial']):
                        infos.append(world.step())
                world.ttnn.synchronize_device(world.device)
                elapsed = time.perf_counter() - start
                actual = world.read(('qpos', 'qvel', 'efc_force', 'contact.frame'))
                name = f"{workload['name']}-{sequence}-{mode}.npz"
                np.savez(folder / name, **actual)
                errors = {key: float(abs(actual[key] - expected[key]).max()) for key in ('qpos', 'qvel')}
                row = dict(workload=workload['name'], sequence=sequence, mode=mode, seconds=elapsed,
                    errors=errors, steps=infos, file=name, output_sha256=digest(folder / name), passed=False)
                report['trials'].append(row)
                write_json(path, report)
                if (not all(np.isfinite(value).all() for value in actual.values())
                    or any(errors[key] >= c[key + '_absolute_bound'] for key in errors)
                    or actual['efc_force'].shape != (37521,) or actual['contact.frame'].shape != (12495, 3, 3)):
                    raise AssertionError('Matched timing violates original numerical/observer bounds')
                storage = 'ground' if workload['name'] == 'initial-ground' else 'full'
                rows = 246 if storage == 'ground' else 37521
                if any((info['contact_storage'], info['constraint_rows']) != (storage, rows) for info in infos):
                    raise ValueError('Timing did not execute declared storage path')
                expected_newton=228 if workload['name']=='actual-cad-g26' and mode=='packed' else rows
                expected_kind='packed64' if expected_newton==228 else 'original'
                if any((info.get('newton_storage'),info.get('newton_constraint_rows'))!=(expected_kind,expected_newton) for info in infos):
                    raise ValueError('Trial must execute the declared original/packed Newton path')
                if workload['name'] == 'actual-cad-g26' and not any('g26' in info['active_groups'] for info in infos):
                    raise ValueError('CAD timing window must exercise actual CAD contact group')
                row['passed'] = True
                write_json(path, report)
                print('ACTIVE_ROWS_MATCHED_TIMING', workload['name'], sequence, mode, elapsed, errors, flush=True)
            trials = [r for r in report['trials'] if r['workload'] == workload['name']]
            original = summary([r['seconds'] for r in trials if r['mode'] == 'original'], 32)
            packed = summary([r['seconds'] for r in trials if r['mode'] == 'packed'], 32)
            ratio = cpu_row['timing']['median_seconds'] / packed['median_seconds']
            report['workloads'].append(dict(workload=workload['name'], original=original, packed=packed, cpu=cpu_row['timing'],
                npu_original_seconds_over_packed_seconds=original['median_seconds'] / packed['median_seconds'],
                cpu_seconds_over_npu_seconds=ratio, speedup_verified=ratio > 1))
        report.update(state='checked', passed=True, numerical_agreement_verified=True,
            speedup_verified=all(row['speedup_verified'] for row in report['workloads']), runtime=world.runtime_metadata())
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
    parser.add_argument('mode', choices=('prepare', 'cpu', 'native'))
    args = parser.parse_args()
    {'prepare': prepare, 'cpu': cpu, 'native': native}[args.mode]()
