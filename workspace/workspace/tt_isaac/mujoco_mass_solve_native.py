"""Physical triangular mass solve component; no connected-physics credit."""
import fcntl,os
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def native():
    folder=DATA/'decplm/mujoco-adaptive/mass-solve-v1';path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve physical mass-solve attempt')
    r=read_json(folder/'reference.json',{})
    assert r.get('passed') and len(r['cases'])==33 and len(r['boundaries'])==4 and closed(r['sources_sha256']) and closed({str(folder/k):v for k,v in r['outputs_sha256'].items()})
    report=dict(state='initializing',passed=False,pid=os.getpid(),cases=[],boundaries=[],physics_cpu_fallback=False,connected_physics_verified=False,speedup_verified=False,sources_sha256={**r['sources_sha256'],**{str(folder/k):v for k,v in r['outputs_sha256'].items()}})
    for p in (Path(__file__),ROOT/'tt_isaac/mujoco_mass_solve_runtime.py',ROOT/'tt_isaac/kernels/mujoco_mass_solve_reader.cpp',folder/'reference.json'):report['sources_sha256'][str(p)]=digest(p)
    device=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);write_json(path,report)
        try:
            import torch,ttnn
            from types import SimpleNamespace
            from .generated_runtime import device_only
            from .mujoco_mass_solve_runtime import DeviceMassSolve
            torch.set_num_threads(1);device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),l1_small_size=32768)
            solver=DeviceMassSolve(device,None);utils=SimpleNamespace(execute_cpu_hoisted_function=lambda xs,f:f(*xs))
            def execute(upper,rhs):
                args=[ttnn.from_torch(torch.from_numpy(v.copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device) for v in (upper,rhs)]
                with device_only(utils):out=solver(*args)
                value=ttnn.to_torch(out).numpy().copy();raw=ttnn.to_torch(solver.raw).numpy().copy().view(np.float64).ravel()
                return value,raw
            for i in range(33):
                with np.load(folder/f'case-{i}.npz') as a:upper=a['upper'].copy();rhs=a['rhs'].copy();expected=a['expected'].copy()
                actual,raw=execute(upper,rhs);assert raw[54]==0
                np.testing.assert_allclose(raw[:54],expected,rtol=1e-10,atol=1e-9)
                np.testing.assert_allclose(actual,expected,rtol=1e-6,atol=1e-6)
                np.savez_compressed(folder/f'native-{i}.npz',actual=actual,raw=raw)
                report['cases'].append(dict(case=i,passed=True,max_error=float(abs(actual-expected).max())));report['state']='running';write_json(path,report)
                print('MASS_SOLVE_NATIVE',i,flush=True)
            for row in r['boundaries']:
                name=row['name']
                with np.load(folder/f'boundary-{name}.npz') as a:actual,raw=execute(a['upper'],a['rhs'])
                assert raw[54]==1 and np.isnan(actual).all()
                np.savez_compressed(folder/f'native-boundary-{name}.npz',actual=actual,raw=raw);report['boundaries'].append(dict(name=name,passed=True))
            actual,raw=execute(upper,rhs);assert raw[54]==0;np.testing.assert_allclose(actual,expected,rtol=1e-6,atol=1e-6)
            np.savez_compressed(folder/'native-recovery.npz',actual=actual,raw=raw)
            report.update(state='checked',passed=True,recovery_verified=True,outputs_sha256={p.name:digest(p) for p in folder.glob('native-*.npz')})
        except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})


if __name__=='__main__':native()
