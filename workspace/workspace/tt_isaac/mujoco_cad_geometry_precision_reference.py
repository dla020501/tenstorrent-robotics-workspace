"""CPU-only isolation of visible-pose and geometric rounding sensitivity."""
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
        raise ValueError('Original current candidate sources required')
    folder = source.parent / 'cad-geometry-precision-reference-v1'
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'reference.json').exists():
        raise FileExistsError('Preserve geometric rounding sensitivity reference')
    model_file = DATA / 'decplm/scene-mjx.mjb'
    model = mujoco.MjModel.from_binary_path(str(model_file))
    inputs, outputs, cases = {}, {}, []
    for seed, spec in enumerate(c['trajectories']):
        file = source / spec['file']
        inputs[str(file)] = digest(file)
        with np.load(file) as a:
            reference = {key: a[key].copy() for key in a.files}
        for variant in ('original-stages', 'rounded-geometry', 'rounded-pose-for-position', 'rounded-pose-and-geometry'):
            data = mujoco.MjData(model)
            for key in ('qpos', 'qvel', 'ctrl'):
                getattr(data, key)[:] = reference['initial_' + key]
            values = {key: [] for key in ('qpos', 'qvel')}
            rows, first = [], None
            for index in range(64):
                private_pose = data.qpos.copy()
                rounded_pose = variant in ('rounded-pose-for-position', 'rounded-pose-and-geometry')
                rounded_geometry = variant in ('rounded-geometry', 'rounded-pose-and-geometry')
                if rounded_pose:
                    data.qpos[:] = data.qpos.astype('float32').astype('float64')
                mujoco.mj_fwdPosition(model, data)
                if rounded_geometry:
                    data.geom_xpos[:] = data.geom_xpos.astype('float32').astype('float64')
                    data.geom_xmat[:] = data.geom_xmat.astype('float32').astype('float64')
                    mujoco.mj_collision(model, data)
                    mujoco.mj_makeConstraint(model, data)
                    mujoco.mj_projectConstraint(model, data)
                if rounded_pose:
                    data.qpos[:] = private_pose
                mujoco.mj_forwardSkip(model, data, mujoco.mjtStage.mjSTAGE_POS, 1)
                mujoco.mj_implicit(model, data)
                errors = {key: float(abs(getattr(data, key) - reference[key][index]).max()) for key in values}
                if variant == 'original-stages':
                    for key in ('qpos', 'qvel', 'qacc'):
                        np.testing.assert_array_equal(getattr(data, key), reference[key][index])
                if first is None and (errors['qpos'] >= 1e-4 or errors['qvel'] >= 1e-3):
                    first = dict(index=index, errors=errors)
                rows.append(dict(index=index, errors=errors, contacts=int(data.ncon)))
                for key in values:
                    values[key].append(getattr(data, key).copy())
            values = {key: np.asarray(value) for key, value in values.items()}
            name = f'{seed}-{variant}.npz'
            np.savez(folder / name, **values)
            outputs[name] = digest(folder / name)
            cases.append(dict(seed=seed, variant=variant, steps=64, first_original_bound_exceeded=first,
                maximum_errors={key: float(abs(value-reference[key]).max()) for key, value in values.items()}, rows=rows, file=name))
    paths = [Path(__file__), model_file, source / 'contract.json',
        ROOT / '.venv-mjx/lib/python3.12/site-packages/mujoco/libmujoco.so.3.3.2']
    result = dict(passed=True, cases=cases, sources_sha256={str(p): digest(p) for p in paths},
        inputs_sha256=inputs, outputs_sha256=outputs, acceptance_bounds_changed=False,
        native_verified=False, connected_physics_verified=False, task_success=False,
        scope='Independent C64-step sensitivity; exact stage baseline then isolated geometry/position-input rounding, not native dynamics, a replacement reference or native proof', checked_at=now())
    write_json(folder / 'reference.json', result)
    print('CAD_GEOMETRY_PRECISION_REFERENCE', [(row['seed'], row['variant'], row['first_original_bound_exceeded']) for row in cases], flush=True)
    return result


if __name__ == '__main__':
    run()
