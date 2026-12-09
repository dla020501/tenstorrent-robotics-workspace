"""Original full-equation overflow fixture; algebra test, not a physical trajectory."""
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest


def prepare():
    import jax
    from .mujoco_allrows_solver_device import build
    folder=DATA/'decplm/mujoco-adaptive/batch-fallback-v1';folder.mkdir(parents=True,exist_ok=True);path=folder/'reference.json'
    if path.exists():raise FileExistsError('Preserve overflow reference attempt')
    full=DATA/'decplm/mujoco-adaptive/allrows-solver-v2';contract=read_json(full/'contract.json');schema=read_json(DATA/'decplm/runtime/schema.json')
    report=dict(passed=False,cases=[],sources_sha256={str(p):digest(p) for p in (Path(__file__),ROOT/'tt_isaac/mujoco_allrows_solver_device.py',ROOT/'tt_isaac/mujoco_allrows_solver_v2.py',ROOT/'tt_isaac/jax_newton.py',full/'contract.json',full/'reference.json',DATA/'decplm/scene-mjx.mjb')},complete_batched_physics_verified=False,cpu_speedup_verified=False,scope='Synthetic finite overflow inputs to unchanged original constraint equations; no physical-trajectory or original-C state credit')
    try:
        programs=build();constraints=jax.jit(programs['constraints'][0],backend='cpu',compiler_options={'xla_disable_hlo_passes':'constant_folding'});newton=jax.jit(programs['newton'][0],backend='cpu')
        with np.load(full/'case-0-constraint-inputs.npz') as a:base=[a[str(i)].copy() for i in contract['input_leaves']]
        with np.load(full/'case-0-newton-inputs.npz') as a:core=[a[str(i)].copy() for i in range(5)]
        for p in (full/'case-0-constraint-inputs.npz',full/'case-0-newton-inputs.npz'):report['sources_sha256'][str(p)]=digest(p)
        for count in (65,80):
            values=[v.copy() for v in base];slot=contract['input_leaves'].index(schema['names']['contact.dist']);values[slot][:]=1.;values[slot][:count]=-1e-6
            assembled=[np.asarray(v) for v in constraints(*values)];args=[*core,*assembled]
            for step in range(50):
                out=[np.asarray(v) for v in newton(*args)];args[0]=out[0]
                if int(out[3]):break
            else:raise ValueError('Overflow original full equations did not converge within 50 iterations')
            assert all(np.isfinite(v).all() for v in out)
            np.savez_compressed(folder/f'overflow-{count}.npz',**{'input_'+str(i):v for i,v in enumerate(values)},**{'core_'+str(i):v for i,v in enumerate(core)},**{'constraint_'+str(i):v for i,v in enumerate(assembled)},**{'output_'+str(i):v for i,v in enumerate(out)})
            report['cases'].append(dict(contacts=count,passed=True,iterations=step+1));print('OVERFLOW_REFERENCE',count,step+1,flush=True)
        report.update(passed=True,input_leaves=contract['input_leaves'],outputs_sha256={p.name:digest(p) for p in folder.glob('overflow-*.npz')})
    except BaseException as error:report['error']=f'{type(error).__name__}: {error}';raise
    finally:write_json(path,{**report,'checked_at':now()})


if __name__=='__main__':prepare()
