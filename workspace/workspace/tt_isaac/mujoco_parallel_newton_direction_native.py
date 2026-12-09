"""Parallel physical Newton directions, including per-environment failure isolation."""
import fcntl,os
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def native():
    folder=DATA/'decplm/mujoco-adaptive/parallel-newton-direction-v1';folder.mkdir(parents=True,exist_ok=True);path=folder/'native.json'
    if path.exists():raise FileExistsError('Preserve batched Newton direction attempt')
    source=DATA/'decplm/mujoco-adaptive/newton-split-v1';r=read_json(source/'reference.json');assert r['passed'] and closed(r['sources_sha256']) and closed({str(source/k):v for k,v in r['outputs_sha256'].items()})
    fixtures=[];sources={**r['sources_sha256'],**{str(source/k):v for k,v in r['outputs_sha256'].items()}}
    for spec in r['cases']:
        with np.load(source/f"case-{spec['case']}.npz") as a:
            for j in range(len(a['matrix'])):fixtures.append((spec['case'],j,a['matrix'][j].copy(),a['gradient'][j].copy(),a['direction'][j].copy()))
    assert len(fixtures)==160
    for p in (Path(__file__),ROOT/'tt_isaac/mujoco_parallel_newton_direction_runtime.py',ROOT/'tt_isaac/kernels/mujoco_parallel_newton_direction_reader.cpp',ROOT/'tt_isaac/kernels/mujoco_precision_implicit.hpp',source/'reference.json'):sources[str(p)]=digest(p)
    report=dict(state='initializing',passed=False,pid=os.getpid(),batches=[],boundaries=[],sources_sha256=sources,physics_cpu_fallback=False,connected_physics_verified=False,speedup_verified=False);device=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);write_json(path,report)
        try:
            import torch,ttnn
            from types import SimpleNamespace
            from .generated_runtime import device_only
            from .mujoco_parallel_newton_direction_runtime import DeviceBatchNewtonDirection
            torch.set_num_threads(1);device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),l1_small_size=32768)
            utils=SimpleNamespace(execute_cpu_hoisted_function=lambda xs,f:f(*xs))
            def execute(solver,matrix,gradient,name):
                args=[ttnn.from_torch(torch.from_numpy(x.copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device) for x in (matrix,gradient)]
                with device_only(utils):out=solver(*args)
                actual=ttnn.to_torch(out).numpy().copy();raw=ttnn.to_torch(solver.raw).numpy().copy().view(np.float64)
                np.savez_compressed(folder/(name+'.npz'),matrix=matrix,gradient=gradient,actual=actual,raw=raw)
                return actual,raw
            for b in (4,16):
                solver=DeviceBatchNewtonDirection(device,utils,b)
                for start in range(0,160,b):
                    specs=fixtures[start:start+b];matrix=np.stack([x[2] for x in specs]);gradient=np.stack([x[3] for x in specs]);expected=np.stack([x[4] for x in specs])
                    actual,raw=execute(solver,matrix,gradient,f'batch-{b}-{start}')
                    np.testing.assert_array_equal(raw[:,54:],np.tile(np.r_[54.,np.zeros(9)],(b,1)))
                    np.testing.assert_allclose(raw[:,:54],expected,rtol=1e-8,atol=1e-8);np.testing.assert_array_equal(actual,raw[:,:54].astype(np.float32))
                    report['batches'].append(dict(batch_size=b,start=start,identities=[[x[0],x[1]] for x in specs],passed=True));report['state']='running';write_json(path,report)
                matrix=np.stack([x[2] for x in fixtures[:b]]);gradient=np.stack([x[3] for x in fixtures[:b]])
                for name in ('singular','nan-matrix','inf-gradient'):
                    m=matrix.copy();g=gradient.copy()
                    if name=='singular':m[1]=0
                    elif name=='nan-matrix':m[1,2,3]=np.nan
                    else:g[1,4]=np.inf
                    actual,raw=execute(solver,m,g,f'boundary-{b}-{name}');assert raw[1,54]!=54 and np.isnan(actual[1]).all()
                    for i in range(b):
                        if i!=1:np.testing.assert_allclose(raw[i,:54],fixtures[i][4],rtol=1e-8,atol=1e-8);assert raw[i,54]==54
                    report['boundaries'].append(dict(batch_size=b,name=name,passed=True))
                actual,raw=execute(solver,matrix,gradient,f'recovery-{b}')
                for i in range(b):np.testing.assert_allclose(raw[i,:54],fixtures[i][4],rtol=1e-8,atol=1e-8)
                print('BATCH_DIRECTION_NATIVE',b,160,flush=True)
            report.update(state='checked',passed=True,recovery_verified=True,outputs_sha256={p.name:digest(p) for p in folder.glob('*.npz')})
        except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})


if __name__=='__main__':native()
