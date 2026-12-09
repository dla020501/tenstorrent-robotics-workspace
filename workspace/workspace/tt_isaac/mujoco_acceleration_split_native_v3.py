"""Physical compact constraint component proof with precomputed selection maps.

Maps are fixture inputs, not a live CPU physics fallback. Device-side selection
and full-world integration are explicitly not established by this proof.
"""
import fcntl
import os
from pathlib import Path
import sys
import numpy as np
from .storage import DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_acceleration_split_export import directory,checked_reference


def native():
    folder=directory();reference=checked_reference();e=read_json(folder/'export.json',{})
    graph=folder/'force/codegen/graph_0'
    if not e.get('passed') or not closed(e.get('sources_sha256')) or e.get('graph_sha256')!=digest(graph/'main.py'):
        raise ValueError('Current successful compact constraint export required')
    path=folder/'native-v3.json'
    if path.exists():raise FileExistsError('Preserve physical component attempt')
    os.environ.update(TT_VISIBLE_DEVICES='0',TT_METAL_TRACE_ALLOC_TRACKING='1');device=None
    report=dict(state='initializing',passed=False,pid=os.getpid(),cases=[],native_verified=False,
        full_physics_integration_verified=False,speedup_verified=False,device_selection_verified=False,
        scope='Original forces including applied joint/body forces plus device triangular solve',
        sources_sha256={str(p):digest(p) for p in (Path(__file__),Path(__file__).with_name('mujoco_acceleration_split_runtime_v3.py'),Path(__file__).with_name('mujoco_mass_solve_runtime.py'),Path(__file__).parent/'kernels/mujoco_mass_solve_reader.cpp',Path(__file__).parent/'kernels/mujoco_mass_solve.h',folder/'export.json',folder/'reference.json',graph/'main.py')},started_at=now())
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write_json(path,report)
        try:
            import torch,ttnn
            from .generated_runtime import device_only
            from .mujoco_acceleration_split_runtime_v3 import AccelerationProgram
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),l1_small_size=32768,trace_region_size=1024*1024*1024)
            utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=ttnn.FabricConfig.DISABLED
            if device.arch()!=ttnn.Arch.BLACKHOLE:raise ValueError('Pinned Blackhole required')
            program=AccelerationProgram(device,utils)
            def upload(x):
                a=np.asarray(x).copy()
                dtype=ttnn.int32 if a.dtype.kind in 'iu' else ttnn.float32
                return ttnn.from_torch(torch.from_numpy(a),dtype=dtype,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            all_values=[]
            for case in reference['cases']:
                with np.load(folder/f"case-{case['case']}.npz") as a:all_values.append([upload(a[str(i)]) for i in range(8)]+[upload(a['upper'])])
            for case in reference['cases']:
                index=case['case'];values=all_values[index]
                with np.load(folder/f'case-{index}.npz') as a:
                    expected={k:a[k].copy() for k in ('force','acceleration')}
                with device_only(utils):
                    if index==0:program.prepare_trace(values,device);program.capture()
                    out=program(values)
                flag=ttnn.to_torch(program.flag).numpy();assert int(flag)==0
                actual={name:ttnn.to_torch(value).numpy().copy() for name,value in zip(expected,out)}
                np.savez_compressed(folder/f'native-v3-case-{index}.npz',**actual)
                errors={}
                for name,value in actual.items():
                    np.testing.assert_allclose(value,expected[name],rtol=1e-4,atol=1e-4)
                    errors[name]=float(abs(value-expected[name]).max())
                report['cases'].append(dict(case=index,passed=True,errors=errors))
                report['state']='running';write_json(path,report)
                print('PRECONSTRAINT_NATIVE',index,errors,flush=True)
            report.update(state='checked',passed=True,native_verified=True,trace_replays=program.replays,trace_allocation_tracking=True,
                outputs_sha256={p.name:digest(p) for p in folder.glob('native-v3-case-*.npz')})
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                if 'program' in locals() and program.trace is not None:ttnn.release_trace(device,program.trace)
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})


if __name__=='__main__':native()
