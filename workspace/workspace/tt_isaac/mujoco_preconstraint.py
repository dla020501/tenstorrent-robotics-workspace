"""Select contacts before evaluating original MJX constraints (CPU proof first).

Selection is exact float32 dist-minus-margin < 0, with no contact epsilon.
Overflow and nonfinite inputs require the existing full NPU path. This module
alone is not a device implementation or a simulator speed claim.
"""
from pathlib import Path
import numpy as np
from .storage import DATA, read_json, write_json, now
from .decplm_parameter_world import digest

CAPACITY = 64
LIMITS = 36


def select_contacts(dist, margin):
    dist, margin = np.asarray(dist), np.asarray(margin)
    if dist.shape != margin.shape or dist.ndim != 1 or dist.dtype != np.float32 or margin.dtype != np.float32:
        raise ValueError('Matching float32 contact distance and margin vectors required')
    if not np.isfinite(dist).all() or not np.isfinite(margin).all():
        return None
    with np.errstate(over='ignore', invalid='ignore'):
        delta = dist - margin
    if not np.isfinite(delta).all():
        return None
    ids = np.flatnonzero(delta < 0).astype(np.int32)
    if len(ids) > CAPACITY:
        return None
    mapping = np.zeros(CAPACITY, dtype=np.int32)
    mapping[:len(ids)] = ids
    return mapping, np.int32(len(ids))


def build():
    import jax
    import jax.numpy as jp
    import mujoco
    from mujoco import mjx
    from mujoco.mjx._src import constraint
    from .decplm_broadphase import metadata
    from .mujoco_cbox_layout import expand_state
    from .mujoco_allrows_solver_device import checked_reference
    folder, reference = checked_reference()
    schema = read_json(DATA/'decplm/runtime/schema.json')
    contract = read_json(folder/'contract.json')
    cmodel = mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'))
    model = mjx.put_model(cmodel)
    state = mjx.make_data(cmodel)
    contact, _, _ = metadata(model, state)
    template, _, _ = expand_state(state.replace(contact=contact), schema)
    if (template.ne, template.nf, template.nl, template.ncon) != (0, 0, 36, 12495) or not np.all(template.contact.dim == 3):
        raise ValueError('This candidate requires the original all-condim3 model')
    leaves, tree = jax.tree_util.tree_flatten(template)
    live = contract['input_leaves']

    def compute(*args):
        values, mapping, count = args[:-2], args[-2], args[-1]
        inputs = list(leaves)
        for index, value in zip(live, values):
            inputs[index] = value
        full = jax.tree_util.tree_unflatten(tree, inputs)
        packed = jax.tree_util.tree_map(lambda x: x[mapping], full.contact)
        valid = jp.arange(CAPACITY) < count
        packed = packed.replace(dim=np.full(CAPACITY, 3),
            efc_address=LIMITS + 3*np.arange(CAPACITY),
            dist=jp.where(valid, packed.dist, packed.includemargin + 1.0))
        result = constraint.make_constraint(model, full.replace(contact=packed, ncon=CAPACITY, nefc=LIMITS+3*CAPACITY))
        valid_rows = jp.concatenate((jp.ones(LIMITS, dtype=bool), jp.repeat(valid, 3)))
        return (jp.where(valid_rows[:, None], result.efc_J, 0),
                jp.where(valid_rows, result.efc_D, 0),
                jp.where(valid_rows, result.efc_aref, 0))
    return compute, template, live, schema, folder, reference


def prepare():
    import jax
    from mujoco.mjx._src import constraint
    folder = DATA/'decplm/mujoco-adaptive/preconstraint-v1'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'reference.json'
    if path.exists():
        raise FileExistsError('Preserve preconstraint evidence')
    function, template, live, schema, source, reference = build()
    compiled = jax.jit(function, backend='cpu', compiler_options={'xla_disable_hlo_passes':'constant_folding'})
    sources = {str(p):digest(p) for p in (Path(__file__), Path(constraint.__file__), source/'reference.json', source/'contract.json')}
    report = dict(state='running', passed=False, sources_sha256=sources, cases=[], inputs_sha256={},
        native_verified=False, speedup_verified=False, full_physics_integration_verified=False,
        capacity=CAPACITY, original_contacts=12495, compact_rows=228, original_rows=37521,
        selection='float32(dist - includemargin) < 0; no epsilon', overflow_full_npu_required=True)
    write_json(path, report)
    try:
        for spec in reference['cases']:
            index = spec['case']
            input_path = source/f'case-{index}-constraint-inputs.npz'
            oracle_path = source/f'case-{index}-constraint-reference.npz'
            for p in (input_path, oracle_path):report['inputs_sha256'][str(p)] = digest(p)
            with np.load(input_path) as a:
                values = [a[str(i)].copy() for i in live]
                dist = a[str(schema['names']['contact.dist'])].copy()
            selection = select_contacts(dist, np.asarray(template.contact.includemargin))
            if selection is None:raise ValueError('Fixture requires full fallback')
            mapping, count = selection
            rows = np.r_[np.arange(LIMITS), LIMITS + (3*mapping[:count,None] + np.arange(3)).ravel()]
            actual = [np.asarray(x) for x in compiled(*values, mapping, count)]
            errors = {}
            with np.load(oracle_path) as oracle:
                omitted = np.setdiff1d(np.arange(37521), rows)
                # Independently verify the full equations really produced zero
                # force-driving terms at every omitted original row.
                np.testing.assert_array_equal(oracle['efc_J'][omitted], 0)
                np.testing.assert_array_equal(oracle['efc_aref'][omitted], 0)
                for name, value in zip(('efc_J','efc_D','efc_aref'), actual):
                    expected = np.zeros_like(value)
                    expected[:len(rows)] = oracle[name][rows]
                    np.testing.assert_allclose(value, expected, rtol=1e-6, atol=1e-5)
                    errors[name] = float(np.max(np.abs(value-expected)))
            np.savez_compressed(folder/f'case-{index}.npz', mapping=mapping, count=count,
                efc_J=actual[0], efc_D=actual[1], efc_aref=actual[2])
            report['cases'].append(dict(case=index, contacts=int(count), errors=errors, passed=True))
            write_json(path, report)
            print('PRECONSTRAINT', index, int(count), errors, flush=True)
        report.update(state='checked', passed=True, outputs_sha256={p.name:digest(p) for p in folder.glob('*.npz')})
    except BaseException as error:
        report.update(state='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        write_json(path, {**report, 'checked_at':now()})


if __name__ == '__main__':
    prepare()
