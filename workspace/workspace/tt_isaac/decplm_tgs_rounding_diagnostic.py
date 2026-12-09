"""Isolate CPU XLA joint-sweep fusion from separate float32 operations.

This diagnosis never changes a physical run or grants native solver credit.
"""
import os
from pathlib import Path
import numpy as np

from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest


def run():
    os.environ['JAX_PLATFORMS']='cpu'
    import jax
    import mujoco
    from . import jax_tgs_island as island
    directory=DATA/'decplm/tgs-variable-frame'
    report=read_json(directory/'reference.json')
    failure=report['failing_joint_fixture']
    file=directory/failure['file']
    if digest(file)!=failure['sha256']:raise ValueError('Failing joint inputs changed')
    with np.load(file) as a:
        args=[a['input.'+str(i)].copy() for i in range(13)]
        expected=[a['expected.'+str(i)].copy() for i in range(6)]
    model_path=DATA/'decplm/interval-wrenches/connected/properties.mjb'
    model=mujoco.MjModel.from_binary_path(str(model_path))
    fn=island.joint_function(model)
    cases=[]
    for name,execute in (('cpu_xla_jit',jax.jit(fn)),
            ('cpu_xla_fast_math_disabled',jax.jit(fn,compiler_options={'xla_cpu_enable_fast_math':False})),
            ('separate_float32_operations',fn)):
        outputs=[np.asarray(x) for x in execute(*args)]
        cases.append(dict(name=name,fields=[dict(index=i,maximum_error=float(abs(x-y).max()),
            passed=bool(np.allclose(x,y,rtol=5e-5,atol=5e-5)),bit_identical=bool(np.array_equal(x,y)))
            for i,(x,y) in enumerate(zip(outputs,expected))]))
    if not all(f['bit_identical'] for f in cases[-1]['fields']):
        raise AssertionError('Separate float32 computation did not reproduce the C++ fixture exactly')
    result=dict(state='checked',checked_at=now(),diagnosis_verified=True,cases=cases,
        failing_inputs_sha256=digest(file),diagnostic_sha256=digest(__file__),
        joint_source_sha256=digest(Path(island.__file__)),model_sha256=digest(model_path),
        existing_rtol=5e-5,existing_atol=5e-5,native_floating_point_behavior_verified=False,
        scope='Identical recorded 16/1 joint inputs and independent C++ outputs: CPU XLA-fused velocity fails the existing gate; separate float32 operations reproduce all six fields bit-for-bit. This does not prove which XLA optimization or native device behavior caused the difference.')
    write_json(directory/'rounding-diagnostic.json',result)
    return result


if __name__=='__main__':
    result=run();print([(c['name'],c['fields'][0]['maximum_error']) for c in result['cases']])
