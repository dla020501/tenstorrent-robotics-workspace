"""CPU gate for unchanged ground equations with a FP64 Newton direction solve."""
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest


def prepare():
    import jax,mujoco
    from mujoco import mjx
    from .mujoco_nativeccd_ground_tiled_device import checked_reference,directory as ground_directory
    from .mujoco_ground_newton_split import programs
    reference=checked_reference();source=ground_directory()
    if mujoco.__version__!='3.3.2':raise ValueError('Pinned original reference required')
    folder=DATA/'decplm/mujoco-adaptive/ground-newton-split-v1';folder.mkdir(parents=True,exist_ok=True)
    path=folder/'reference.json'
    if path.exists():raise FileExistsError('Preserve ground split Newton reference')
    model=mjx.put_model(mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb')))
    linear,advance=programs(model);linear=jax.jit(linear,backend='cpu');advance=jax.jit(advance,backend='cpu')
    paths=[Path(__file__),ROOT/'tt_isaac/mujoco_ground_newton_split.py',ROOT/'tt_isaac/mujoco_newton_split.py',ROOT/'tt_isaac/jax_newton.py',ROOT/'tt_isaac/jax_contact_solver.py',source/'reference.json']
    report=dict(state='running',passed=False,cases=[],native_verified=False,connected_physics_verified=False,speedup_verified=False,
        sources_sha256={**reference['sources_sha256'],**{str(p):digest(p) for p in paths},**{str(source/k):v for k,v in reference['fixtures_sha256'].items()}})
    write_json(path,report)
    try:
        for i,spec in enumerate(reference['cases']):
            with np.load(source/f'case-{i}-newton-inputs.npz') as a:values=[a[str(n)].copy() for n in range(8)]
            matrices=[];gradients=[];directions=[]
            for iteration in range(50):
                matrix,gradient=[np.asarray(x) for x in linear(*values)]
                matrix64=(matrix.astype(np.float64)+matrix.astype(np.float64).T)*.5
                factor=np.linalg.cholesky(matrix64)
                direction=-np.linalg.solve(factor.T,np.linalg.solve(factor,gradient.astype(np.float64)))
                matrices.append(matrix);gradients.append(gradient);directions.append(direction)
                out=advance(direction.astype(np.float32),*values);values[0]=out[0]
                if int(out[3]):break
            else:raise ValueError('Original50iteration limit exceeded')
            actual=[np.asarray(x) for x in out]
            if not all(np.isfinite(x).all() for x in actual):raise FloatingPointError('Nonfinite ground Newton')
            with np.load(source/f'case-{i}-newton-reference.npz') as a:
                error=float(abs(actual[0]-a['0']).max())
                for k in range(3):np.testing.assert_allclose(actual[k],a[str(k)],rtol=1e-4,atol=1e-2)
            if (error+spec['max_c_qacc_error'])*.005>=1e-3:raise ValueError('Original conservative C velocity budget exceeded')
            np.savez_compressed(folder/f'case-{i}.npz',matrix=np.asarray(matrices),gradient=np.asarray(gradients),direction=np.asarray(directions),acceleration=actual[0],force=actual[1])
            report['cases'].append(dict(case=i,passed=True,iterations=iteration+1,acceleration_error=error));write_json(path,report)
            print('GROUND_SPLIT_NEWTON_CPU',i,iteration+1,error,flush=True)
        report.update(state='checked',passed=True,outputs_sha256={p.name:digest(p) for p in folder.glob('*.npz')})
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})


if __name__=='__main__':prepare()
