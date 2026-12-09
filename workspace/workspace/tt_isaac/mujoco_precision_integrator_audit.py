"""Independent original-C replay of actual FP64 device integration outputs."""
import numpy as np
from .storage import DATA, read_json, write_json, now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_precision_integrator import directory, checked


def audit():
    import mujoco
    if mujoco.__version__ != '3.3.2':
        raise ValueError('Pinned independent original C required')
    c, folder = checked(), directory()
    n = read_json(folder / 'native.json', {})
    path = folder / 'audit.json'
    if path.exists():
        raise FileExistsError('Preserve independent precision component audit')
    if (not n.get('passed') or not n.get('native_verified') or n.get('state') != 'checked'
        or not closed(n.get('sources_sha256')) or n.get('contract_sha256') != digest(folder / 'contract.json')
        or n.get('device_contract_sha256') != digest(folder / 'device-contract.json')
        or [r.get('case') for r in n.get('cases', [])] != list(range(88))
        or [r.get('index') for r in n.get('persistent_steps', [])] != list(range(64))):
        raise ValueError('Complete actual native component records required')
    model = mujoco.MjModel.from_binary_path(str(DATA / 'decplm/scene-mjx.mjb'))
    report = dict(state='running', passed=False, cases=[], persistent_steps=[],
        native_sha256=digest(folder / 'native.json'), contract_sha256=digest(folder / 'contract.json'),
        auditor_sha256=digest(__file__), connected_physics_verified=False, task_success=False)
    def load(row):
        name = row.get('file', '')
        if not row.get('passed') or not closed({str(folder / name): row.get('output_sha256')}):
            raise ValueError('Actual physical output changed')
        with np.load(folder / name) as a:
            return {key: a[key].copy() for key in a.files}
    def advance(state, acceleration):
        result = state.copy()
        result[57:111] += acceleration.astype('float64') * model.opt.timestep
        mujoco.mj_integratePos(model, result[:57], result[57:111], model.opt.timestep)
        result[111] += model.opt.timestep
        return result
    try:
        for spec, row in zip(c['cases'], n['cases'], strict=True):
            actual = load(row)
            with np.load(folder / spec['file']) as a:
                initial = a['initial'].copy()
                expected_velocity = a['expected_velocity'].copy()
            expected = advance(initial, actual['acceleration'])
            np.testing.assert_allclose(actual['raw'], expected, rtol=1e-12, atol=1e-12)
            for key, value in [('time', expected[111]), ('qpos', expected[:57]), ('qvel', expected[57:111])]:
                np.testing.assert_array_equal(actual[key], np.asarray(value, dtype='float32'))
            error = float(abs(initial[57:111].astype('float32') + actual['acceleration'] * np.float32(.005) - expected_velocity).max())
            if error >= 1e-3:
                raise AssertionError('Original implicit velocity error bound exceeded')
            report['cases'].append(dict(case=spec['case'], passed=True, file=row['file'],
                output_sha256=row['output_sha256'], raw_error=float(abs(actual['raw']-expected).max()), velocity_error=error))
        # Replay persistent state using the last actual native acceleration.
        acceleration = actual['acceleration'].copy()
        expected = initial.copy()
        for row in n['persistent_steps']:
            actual = load(row)
            expected = advance(expected, acceleration)
            np.testing.assert_allclose(actual['raw'], expected, rtol=1e-12, atol=1e-12)
            report['persistent_steps'].append(dict(index=row['index'], passed=True, file=row['file'],
                output_sha256=row['output_sha256'], raw_error=float(abs(actual['raw']-expected).max())))
        report.update(state='checked', passed=True, independent_original_c_verified=True,
            maximum_raw_error=max(row['raw_error'] for row in report['cases']+report['persistent_steps']))
    except BaseException as error:
        report.update(state='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        write_json(path, {**report, 'checked_at': now()})
    print('PRECISION_INTEGRATOR_C_AUDIT', len(report['cases']), len(report['persistent_steps']), report['maximum_raw_error'], flush=True)
    return report


if __name__ == '__main__':
    audit()
