"""Independent C replay and raw-output audit for the complete CAD world."""
import argparse
from pathlib import Path
import numpy as np
from .storage import DATA, read_json, write_json, now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .decplm_replay_probe import BroadphaseOracle


def verify_active(actual):
    jac,weight,target,friction=(actual['active_full_'+k] for k in ('jac','weight','target','friction'))
    if jac.shape!=(37521,54) or target.shape!=(37521,) or weight.shape!=(37521,) or friction.shape!=(12495,5):
        raise ValueError('Every original constraint and material row required')
    ids=np.flatnonzero(np.any(jac[36:].reshape(12495,162)!=0,axis=1)|np.any(target[36:].reshape(12495,3)!=0,axis=1))
    if len(ids)>64:raise ValueError('Packed execution must never overflow capacity')
    np.testing.assert_array_equal(actual['active_status'],np.r_[0,len(ids),np.zeros(6)])
    np.testing.assert_array_equal(actual['active_mapping'],np.r_[ids,np.full(64-len(ids),-1)])
    mapping=np.r_[np.arange(36),36+(ids[:,None]*3+np.arange(3)).ravel()]
    missing=np.setdiff1d(np.arange(37521),mapping)
    np.testing.assert_array_equal(jac[missing],0.);np.testing.assert_array_equal(target[missing],0.)
    for key,full in [('jac',jac),('weight',weight),('target',target)]:
        packed=actual['active_'+key]
        np.testing.assert_array_equal(packed[:len(mapping)],full[mapping]);np.testing.assert_array_equal(packed[len(mapping):],0.)
    np.testing.assert_array_equal(actual['active_friction'][:len(ids)],friction[ids]);np.testing.assert_array_equal(actual['active_friction'][len(ids):],1.)
    expected=np.zeros(37521,dtype='float32');expected[mapping]=actual['active_force'][:len(mapping)]
    np.testing.assert_array_equal(actual['efc_force'],expected)


def audit(folder):
    import mujoco
    if mujoco.__version__ != '3.3.2':
        raise ValueError('Pinned independent MuJoCo C required')
    folder = Path(folder)
    saved_cases = {'cad-connected-v3': 23, 'cad-connected-v4': 24, 'cad-connected-v5': 25, 'cad-connected-v6': 26, 'active-rows-connected-v1': 26}.get(folder.name, 22)
    total_steps = saved_cases + 64 + 256 + 16
    path = folder / 'audit.json'
    if path.exists():
        raise FileExistsError('Preserve independent connected audit')
    c = read_json(folder / 'contract.json', {})
    n = read_json(folder / 'native.json', {})
    if (not c.get('passed') or not closed(c.get('sources_sha256'))
        or not closed(c.get('recorded_sources_sha256'))
        or not closed({str(folder / key): sha for key, sha in c.get('files_sha256', {}).items()})
        or not n.get('passed') or n.get('state') != 'checked'
        or n.get('contract_sha256') != digest(folder / 'contract.json')
        or n.get('physics_cpu_fallback') is not False or not n.get('connected_physics_verified')):
        raise ValueError('Complete source-closed native trajectory required')
    schema = read_json(DATA / 'decplm/runtime/schema.json')
    model = mujoco.MjModel.from_binary_path(str(DATA / 'decplm/scene-mjx.mjb'))
    oracle = BroadphaseOracle(DATA / 'decplm')
    report = dict(state='running', passed=False, rows=[], auditor_sha256=digest(__file__),
        native_sha256=digest(folder / 'native.json'), contract_sha256=digest(folder / 'contract.json'),
        connected_physics_verified=False, speedup_verified=False, task_success=False, packed_steps_verified=0)

    def sequence(file, rows, count, kind, seed=None):
        if len(rows) != count:
            raise ValueError('Every declared connected physics step required')
        with np.load(folder / file) as a:
            reference = {key: a[key].copy() for key in a.files}
        data = mujoco.MjData(model)
        for key in ('qpos', 'qvel', 'ctrl'):
            value = reference['initial_' + key]
            if value.dtype != np.float32:
                raise ValueError('Identical native FP32 reset inputs required')
            getattr(data, key)[:] = value
        private = np.r_[data.qpos.copy(), data.qvel.copy(), 0.]
        for index, row in enumerate(rows):
            if not row.get('passed') or row.get('index') != index:
                raise ValueError('Passed ordered native outputs required')
            if seed is not None and row.get('seed') != seed:
                raise ValueError('Native continuation seed mismatch')
            name = row.get('output_file', '')
            if Path(name).name != name or not closed({str(folder / name): row.get('output_sha256')}):
                raise ValueError('Native raw output changed')
            with np.load(folder / name) as a:
                actual = {key: a[key].copy() for key in a.files}
            storage=row.get('info',{}).get('newton_storage')
            if storage=='packed64':
                if row['info'].get('newton_constraint_rows')!=228:raise ValueError('Actual compact Newton row count mismatch')
                verify_active(actual);report['packed_steps_verified']+=1
            elif storage!='original':raise ValueError('Declared actual Newton storage required')

            if folder.name in ('cad-connected-v4', 'cad-connected-v5', 'cad-connected-v6', 'active-rows-connected-v1'):
                raw = actual['private_f64_state']
                if raw.shape != (112,) or raw.dtype != np.float64:
                    raise ValueError('Complete private device FP64 state required')
                wanted = private[:57].copy()
                mujoco.mj_integratePos(model, wanted, raw[57:111], model.opt.timestep)
                np.testing.assert_allclose(raw[:57], wanted, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(raw[111], private[111] + model.opt.timestep, rtol=0, atol=1e-14)
                np.testing.assert_array_equal(actual['qpos'], raw[:57].astype('float32'))
                np.testing.assert_array_equal(actual['qvel'], raw[57:111].astype('float32'))
                if folder.name in ('cad-connected-v6','active-rows-connected-v1'):
                    acceleration=actual['implicit_acceleration']
                    implicit_raw=actual['implicit_raw']
                    if acceleration.shape!=(54,) or acceleration.dtype!=np.float32 or implicit_raw.shape!=(64,) or implicit_raw.dtype!=np.float64:
                        raise ValueError('Complete actual implicit solve outputs required')
                    np.testing.assert_array_equal(implicit_raw[54:],np.r_[54.,np.zeros(9)])
                    np.testing.assert_array_equal(acceleration,implicit_raw[:54].astype('float32'))
                    np.testing.assert_allclose(raw[57:111],private[57:111]+acceleration.astype('float64')*.005,rtol=1e-12,atol=1e-12)
                if folder.name in ('cad-connected-v5','cad-connected-v6','active-rows-connected-v1'):
                    kinematics=mujoco.MjData(model);kinematics.qpos[:]=private[:57]
                    mujoco.mj_kinematics(model,kinematics)
                    for key in ('geom_xpos','geom_xmat'):
                        wanted=getattr(kinematics,key).reshape(actual[key].shape).astype('float32')
                        np.testing.assert_allclose(actual[key],wanted,rtol=1e-6,atol=2e-7)
                private = raw.copy()
            mujoco.mj_step(model, data)
            errors = {}
            for key in ('qpos', 'qvel', 'qacc'):
                np.testing.assert_array_equal(reference[key][index], getattr(data, key))
                if key != 'qacc':
                    errors[key] = float(abs(actual[key] - getattr(data, key)).max())
                    if errors[key] >= c[key + '_absolute_bound'] or errors[key] != row['errors'][key]:
                        raise AssertionError('Independent original connected physics bound failed')
            pairs, groups = oracle.evaluate(actual['geom_xpos'], actual['geom_xmat'])
            if actual['pairs'].shape != (2402,) or actual['groups'].shape != (185,):
                raise ValueError('Every original broadphase pair and group required')
            np.testing.assert_array_equal(actual['pairs'], pairs)
            np.testing.assert_array_equal(actual['groups'], groups)
            active = [g['id'] for g, flag in zip(schema['groups'], groups, strict=True) if flag]
            if active != row['info']['active_groups']:
                raise ValueError('Recorded active groups differ from actual native flags')
            if actual['efc_force'].shape != (37521,) or actual['contact.frame'].shape != (12495, 3, 3):
                raise ValueError('Complete original force/contact observers required')
            if not all(np.isfinite(value).all() for value in actual.values()):
                raise FloatingPointError('Nonfinite native state/observer')
            if kind == 'forced_switches':
                expected = ('full', 37521) if index % 2 else ('ground', 246)
                if (row['info']['contact_storage'], row['info']['constraint_rows']) != expected:
                    raise ValueError('Actual full/ground switch differs from original contract')
                if index%2 and (storage!='original' or row['info'].get('newton_constraint_rows')!=37521):
                    raise ValueError('Forced original full37521-row solve must remain exercised')
            report['rows'].append(dict(kind=kind, seed=seed, index=index, errors=errors,
                output_file=name, output_sha256=digest(folder / name), passed=True))

    try:
        if len(n.get('cases', [])) != saved_cases or len(c['cases']) != saved_cases:
            raise ValueError('All declared saved states required')
        for spec, row in zip(c['cases'], n['cases'], strict=True):
            if row.get('case') != spec['case']:
                raise ValueError('Saved-state case identity changed')
            sequence(spec['file'], [row], 1, 'cases')
        sequence('own-state-reference.npz', n.get('own_state', []), 64, 'own_state')
        if len(n.get('continuations', [])) != 256 or len(c['trajectories']) != 4:
            raise ValueError('All four 64-step actual CAD continuations required')
        for seed, spec in enumerate(c['trajectories']):
            sequence(spec['file'], n['continuations'][seed * 64:(seed + 1) * 64], 64, 'continuations', seed)
        sequence('own-state-reference.npz', n.get('forced_switches', []), 16, 'forced_switches')
        if report['packed_steps_verified']<=0:raise ValueError('Candidate must execute actual packed full-scene physics')
        if len(report['rows']) != total_steps:
            raise ValueError('Complete original connected scope required')
        report.update(state='checked', passed=True, connected_physics_verified=True, physics_steps=total_steps,
            independent_c_reference_replayed=True, all_original_broadphase_flags_exact=True,
            all_original_observer_rows_preserved=True)
        if folder.name in ('cad-connected-v4', 'cad-connected-v5', 'cad-connected-v6', 'active-rows-connected-v1'):
            report['private_f64_state_continuity_verified'] = True
        if folder.name in ('cad-connected-v5','cad-connected-v6','active-rows-connected-v1'):
            report['original_c_kinematics_verified'] = True
        if folder.name in ('cad-connected-v6','active-rows-connected-v1'):
            report['implicit_acceleration_continuity_verified'] = True
            report['all_zero_rows_compaction_verified'] = True
            report['original_full_fallback_switches_verified'] = True
    except BaseException as error:
        report.update(state='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        write_json(path, {**report, 'checked_at': now()})
    print('CAD_CONNECTED_INDEPENDENT_AUDIT', len(report['rows']), flush=True)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--profile', default='active-rows-connected-v1', choices=('active-rows-connected-v1',))
    args = p.parse_args()
    audit(DATA / 'decplm/mujoco-adaptive' / args.profile)
