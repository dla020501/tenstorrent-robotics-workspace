"""Independent CPU sensitivity probe; never a live native fallback or new bound."""
from pathlib import Path
import numpy as np
from .storage import ROOT, DATA, read_json, write_json, now
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def run():
    import mujoco
    if mujoco.__version__ != '3.3.2':
        raise ValueError('Pinned independent original C required')
    source = DATA / 'decplm/mujoco-adaptive/cad-connected-v3'
    contract = read_json(source / 'contract.json')
    if not closed(contract['sources_sha256']):
        raise ValueError('Original native candidate sources changed')
    folder = source.parent / 'cad-precision-reference-v1'
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'reference.json').exists():
        raise FileExistsError('Preserve independent precision sensitivity reference')
    model = mujoco.MjModel.from_binary_path(str(DATA / 'decplm/scene-mjx.mjb'))
    records, files, inputs = [], {}, {}
    for seed, trajectory in enumerate(contract['trajectories']):
        file = source / trajectory['file']
        inputs[str(file)] = digest(file)
        with np.load(file) as a:
            reference = {key: a[key].copy() for key in a.files}
        for variant, rounded in [('original-f64', ()), ('rounded-state', ('qpos', 'qvel')),
                                 ('rounded-state-warmstart', ('qpos', 'qvel', 'qacc_warmstart'))]:
            data = mujoco.MjData(model)
            for key in ('qpos', 'qvel', 'ctrl'):
                getattr(data, key)[:] = reference['initial_' + key]
            arrays = {key: [] for key in ('qpos', 'qvel')}
            first = None
            for index in range(64):
                mujoco.mj_step(model, data)
                for key in rounded:
                    value = getattr(data, key)
                    value[:] = value.astype('float32').astype('float64')
                errors = {key: float(abs(getattr(data, key) - reference[key][index]).max()) for key in arrays}
                if not rounded:
                    for key in ('qpos', 'qvel', 'qacc'):
                        np.testing.assert_array_equal(getattr(data, key), reference[key][index])
                if first is None and (errors['qpos'] >= 1e-4 or errors['qvel'] >= 1e-3):
                    first = dict(index=index, errors=errors)
                for key in arrays:
                    arrays[key].append(getattr(data, key).copy())
            arrays = {key: np.asarray(value) for key, value in arrays.items()}
            name = f'{seed}-{variant}.npz'
            np.savez(folder / name, **arrays)
            files[name] = digest(folder / name)
            records.append(dict(seed=seed, variant=variant, first_original_bound_exceeded=first,
                maximum_errors={key: float(abs(value - reference[key]).max()) for key, value in arrays.items()},
                at_native_failed_index55={key: float(abs(value[55] - reference[key][55]).max()) for key, value in arrays.items()},
                steps=64, file=name))
    sources = [Path(__file__), DATA / 'decplm/scene-mjx.mjb', source / 'contract.json',
        ROOT / '.venv-mjx/lib/python3.12/site-packages/mujoco/libmujoco.so.3.3.2']
    report = dict(passed=True, cases=records, sources_sha256={str(p): digest(p) for p in sources},
        inputs_sha256=inputs, outputs_sha256=files, native_verified=False, connected_physics_verified=False,
        task_success=False, acceptance_bounds_changed=False,
        scope='Separate original-scene CPU precision sensitivity; rounding state after C physics is not native FP32 arithmetic, an accuracy lower bound, or a replacement acceptance reference',
        checked_at=now())
    write_json(folder / 'reference.json', report)
    print('CAD_PRECISION_REFERENCE', [(r['seed'], r['variant'], r['first_original_bound_exceeded']) for r in records], flush=True)
    return report


if __name__ == '__main__':
    run()
