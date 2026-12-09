"""CPU gate for split Newton with a higher precision 54x54 direction solve.

Reference preparation only; no live NPU execution uses this NumPy solve.
"""
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest


def prepare():
    import jax
    import mujoco
    from mujoco import mjx
    from .mujoco_active_rows_reference import checked,directory as active_directory
    from .mujoco_newton_split import programs
    checked()
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned reference required')
    folder=DATA/'decplm/mujoco-adaptive/newton-split-v1';folder.mkdir(parents=True,exist_ok=True)
    path=folder/'reference.json'
    if path.exists():raise FileExistsError('Preserve split Newton attempt')
    source=active_directory();full=DATA/'decplm/mujoco-adaptive/allrows-solver-v2'
    model=mjx.put_model(mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb')))
    linear,advance=programs(model);linear=jax.jit(linear,backend='cpu');advance=jax.jit(advance,backend='cpu')
    report=dict(state='running',passed=False,cases=[],native_verified=False,connected_physics_verified=False,speedup_verified=False,
        sources_sha256={str(p):digest(p) for p in (Path(__file__),ROOT/'tt_isaac/mujoco_newton_split.py',ROOT/'tt_isaac/jax_newton.py',ROOT/'tt_isaac/jax_contact_solver.py',source/'reference.json',full/'reference.json')})
    write_json(path,report)
    try:
        for i,spec in enumerate(read_json(full/'reference.json')['cases']):
            with np.load(source/f'case-{i}-inputs.npz') as a:
                values=[a[str(n)].copy() for n in range(8)];ids=a['ids'].copy()
            matrices=[];gradients=[];directions=[]
            for iteration in range(50):
                matrix,gradient=[np.asarray(x) for x in linear(*values)]
                # Match Cholesky's symmetric interpretation of its input.
                matrix64=(matrix.astype(np.float64)+matrix.astype(np.float64).T)*.5
                factor=np.linalg.cholesky(matrix64)
                direction=-np.linalg.solve(factor.T,np.linalg.solve(factor,gradient.astype(np.float64)))
                matrices.append(matrix);gradients.append(gradient);directions.append(direction)
                out=advance(direction.astype(np.float32),*values);values[0]=out[0]
                if int(out[3]):break
            else:raise ValueError('Original50iteration limit exceeded')
            actual=[np.asarray(x) for x in out]
            expanded=np.zeros(37521,np.float32);rows=np.r_[np.arange(36),36+(ids[:,None]*3+np.arange(3)).ravel()]
            expanded[rows]=actual[1][:len(rows)]
            with np.load(full/f'case-{i}-newton-reference.npz') as a:
                error=float(abs(actual[0]-a['0']).max())
                np.testing.assert_allclose(actual[0],a['0'],rtol=1e-4,atol=1e-2)
                np.testing.assert_allclose(expanded,a['1'],rtol=1e-4,atol=1e-2)
            if spec['max_c_qacc_error'] is not None and (error+spec['max_c_qacc_error'])*.005>=1e-3:
                raise ValueError('Original conservative C velocity budget exceeded')
            np.savez_compressed(folder/f'case-{i}.npz',matrix=np.asarray(matrices),gradient=np.asarray(gradients),direction=np.asarray(directions),acceleration=actual[0],force=expanded)
            report['cases'].append(dict(case=i,passed=True,iterations=iteration+1,acceleration_error=error));write_json(path,report)
            print('SPLIT_NEWTON_CPU',i,iteration+1,error,flush=True)
        report.update(state='checked',passed=True,outputs_sha256={p.name:digest(p) for p in folder.glob('*.npz')})
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})


if __name__=='__main__':prepare()
