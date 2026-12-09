"""CPU-only isolation of mass/force rounding over the full original scene."""
from pathlib import Path
import numpy as np
from .storage import ROOT, DATA, read_json, write_json, now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def run():
    import mujoco
    if mujoco.__version__ != '3.3.2':
        raise ValueError('Pinned independent C required')
    source = DATA / 'decplm/mujoco-adaptive/cad-connected-v4'
    c = read_json(source / 'contract.json')
    if not closed(c['sources_sha256']):
        raise ValueError('Current candidate sources required')
    folder = source.parent / 'cad-dynamics-precision-reference-v1'
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'reference.json').exists():
        raise FileExistsError('Preserve dynamics rounding sensitivity')
    model_file = DATA / 'decplm/scene-mjx.mjb'
    model = mujoco.MjModel.from_binary_path(str(model_file))
    cases, inputs, outputs = [], {}, {}
    for seed, spec in enumerate(c['trajectories']):
        file = source / spec['file']
        inputs[str(file)] = digest(file)
        with np.load(file) as a:
            reference = {key: a[key].copy() for key in a.files}
        for variant in ('original-stages', 'rounded-mass', 'rounded-force', 'rounded-mass-and-force'):
            data = mujoco.MjData(model)
            for key in ('qpos', 'qvel', 'ctrl'):
                getattr(data, key)[:] = reference['initial_' + key]
            positions, velocities, rows = [], [], []
            first = None
            for index in range(64):
                mujoco.mj_fwdPosition(model, data)
                if variant in ('rounded-mass', 'rounded-mass-and-force'):
                    data.qM[:] = data.qM.astype('float32').astype('float64')
                    mujoco.mj_factorM(model, data)
                    mujoco.mj_projectConstraint(model, data)
                mujoco.mj_fwdVelocity(model, data)
                mujoco.mj_fwdActuation(model, data)
                mujoco.mj_fwdAcceleration(model, data)
                if variant in ('rounded-force', 'rounded-mass-and-force'):
                    data.qfrc_smooth[:] = data.qfrc_smooth.astype('float32').astype('float64')
                    smooth = np.empty((1, model.nv))
                    mujoco.mj_solveM(model, data, smooth, data.qfrc_smooth.reshape(1, -1))
                    data.qacc_smooth[:] = smooth[0]
                mujoco.mj_fwdConstraint(model, data)
                mujoco.mj_implicit(model, data)
                errors = {key: float(abs(getattr(data, key) - reference[key][index]).max()) for key in ('qpos', 'qvel')}
                if variant == 'original-stages':
                    for key in ('qpos', 'qvel', 'qacc'):
                        np.testing.assert_array_equal(getattr(data, key), reference[key][index])
                if first is None and (errors['qpos'] >= 1e-4 or errors['qvel'] >= 1e-3):
                    first = dict(index=index, errors=errors)
                positions.append(data.qpos.copy())
                velocities.append(data.qvel.copy())
                rows.append(dict(index=index, errors=errors, contacts=int(data.ncon)))
            arrays = dict(qpos=np.asarray(positions), qvel=np.asarray(velocities))
            name = f'{seed}-{variant}.npz'
            np.savez(folder / name, **arrays)
            outputs[name] = digest(folder / name)
            cases.append(dict(seed=seed, variant=variant, steps=64, first_original_bound_exceeded=first,
                maximum_errors={key: float(abs(value - reference[key]).max()) for key, value in arrays.items()}, rows=rows, file=name))
    sources = [Path(__file__), model_file, source / 'contract.json',
        ROOT / '.venv-mjx/lib/python3.12/site-packages/mujoco/libmujoco.so.3.3.2']
    report = dict(passed=True, cases=cases, sources_sha256={str(p): digest(p) for p in sources}, inputs_sha256=inputs,
        outputs_sha256=outputs, native_verified=False, connected_physics_verified=False, task_success=False,
        acceptance_bounds_changed=False, scope='Independent full-scene C64-step mass/force rounding sensitivity; not all native FP32 arithmetic, a replacement reference or proof of cause', checked_at=now())
    write_json(folder / 'reference.json', report)
    print('CAD_DYNAMICS_PRECISION_REFERENCE', [(r['seed'], r['variant'], r['first_original_bound_exceeded']) for r in cases], flush=True)
    return report


if __name__ == '__main__':
    run()
