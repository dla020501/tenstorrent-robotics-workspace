"""Physical validation of every split-Newton reference linear solve."""
import fcntl,os,sys
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed


def native():
    os.environ['TT_VISIBLE_DEVICES']='0'
    folder=DATA/'decplm/mujoco-adaptive/ground-newton-split-v1';reference=read_json(folder/'reference.json',{})
    if not reference.get('passed') or len(reference.get('cases',[]))!=8 or not closed(reference['sources_sha256']) or not closed({str(folder/k):v for k,v in reference['outputs_sha256'].items()}):raise ValueError('Complete current split reference required')
    path=folder/'native-direction.json'
    if path.exists():raise FileExistsError('Preserve device direction attempt')
    report=dict(state='initializing',passed=False,pid=os.getpid(),cases=[],boundaries=[],native_verified=False,connected_physics_verified=False,speedup_verified=False,
        sources_sha256={str(p):digest(p) for p in (Path(__file__),ROOT/'tt_isaac/mujoco_newton_direction_runtime.py',ROOT/'tt_isaac/kernels/mujoco_newton_direction_reader.cpp',ROOT/'tt_isaac/kernels/mujoco_precision_implicit.hpp',folder/'reference.json')})
    device=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);write_json(path,report)
        try:
            import torch,ttnn
            from .generated_runtime import device_only
            from .mujoco_newton_direction_runtime import DeviceNewtonDirection
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED);solver=DeviceNewtonDirection(device,utils)
            def execute(matrix,gradient):
                inputs=[ttnn.from_torch(torch.from_numpy(x.copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device) for x in (matrix,gradient)]
                with device_only(utils):out=solver(*inputs)
                return ttnn.to_torch(out).numpy().copy(),ttnn.to_torch(solver.raw).numpy().copy().view(np.float64).ravel()
            for spec in reference['cases']:
                i=spec['case'];outputs=[];raws=[];errors=[]
                with np.load(folder/f'case-{i}.npz') as a:
                    for matrix,gradient,expected in zip(a['matrix'],a['gradient'],a['direction'],strict=True):
                        out,raw=execute(matrix,gradient)
                        outputs.append(out);raws.append(raw)
                        np.testing.assert_array_equal(raw[54:],np.r_[54.,np.zeros(9)])
                        np.testing.assert_allclose(raw[:54],expected,rtol=1e-8,atol=1e-8)
                        np.testing.assert_allclose(out,expected.astype(np.float32),rtol=1e-6,atol=1e-6)
                        np.testing.assert_array_equal(out,raw[:54].astype(np.float32))
                        errors.append(float(abs(raw[:54]-expected).max()))
                np.savez_compressed(folder/f'direction-{i}.npz',direction=np.asarray(outputs),raw=np.asarray(raws))
                report['cases'].append(dict(case=i,passed=True,solves=len(outputs),max_raw_error=max(errors)));write_json(path,report)
                print('DIRECTION_NATIVE',i,len(outputs),max(errors),flush=True)
            for name,matrix,gradient,valid in [('identity',np.eye(54,dtype=np.float32),np.ones(54,np.float32),True),('singular',np.zeros((54,54),np.float32),np.ones(54,np.float32),False),('nonfinite',np.full((54,54),np.nan,np.float32),np.ones(54,np.float32),False)]:
                out,raw=execute(matrix,gradient)
                if valid:np.testing.assert_array_equal(out,-np.ones(54,np.float32))
                elif not np.isnan(out).all() or raw[54]==54:raise ValueError('Invalid solve must fail visibly')
                np.savez(folder/f'direction-boundary-{name}.npz',direction=out,raw=raw)
                report['boundaries'].append(dict(name=name,passed=True))
            report.update(state='checked',passed=True,native_verified=True,outputs_sha256={p.name:digest(p) for p in folder.glob('direction-*.npz')})
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})


if __name__=='__main__':native()
