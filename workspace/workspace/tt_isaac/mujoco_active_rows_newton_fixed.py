"""Separate native attempt with all persistent buffers prepared before trace."""
import fcntl
import os
import sys
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_active_rows_reference import directory,checked as cpu_checked
from .mujoco_active_rows_newton import checked_export,native_sources


def native():
    e=checked_export();c=cpu_checked();folder=directory();path=folder/'native-newton-fixed.json'
    if path.exists():raise FileExistsError('Preserve tracked native attempt')
    os.environ.update(TT_VISIBLE_DEVICES='0',TT_METAL_TRACE_ALLOC_TRACKING='1')
    report=dict(state='initializing',passed=False,pid=os.getpid(),device=0,cases=[],sources_sha256={**native_sources(),str(Path(__file__)):digest(__file__),str(ROOT/'tt_isaac/mujoco_active_rows_fixed_runtime.py'):digest(ROOT/'tt_isaac/mujoco_active_rows_fixed_runtime.py')},
        export_sha256=digest(folder/'export.json'),pack_sha256=digest(folder/'native-pack.json'),native_verified=False,
        trace_allocation_tracking=True,persistent_public_pack_slots=True,physics_cpu_fallback=False,connected_physics_verified=False,speedup_verified=False,task_success=False,started_at=now())
    device=None
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            write_json(path,report);import torch,ttnn
            from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
            if not TRACE_ALLOC_TRACKING:raise RuntimeError('Trace allocation tracking must remain enabled')
            from .generated_runtime import device_only
            from .decplm_world import Program
            from .mujoco_active_rows_fixed_runtime import FixedDeviceActiveRows as DeviceActiveRows
            from .mujoco_active_rows_device import fixture
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),l1_small_size=32768,trace_region_size=1024*1024*1024)
            utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=ttnn.FabricConfig.DISABLED
            packer=DeviceActiveRows(device,utils);solver=Program(folder/'newton/codegen/graph_0',utils)
            def upload(x):return ttnn.from_torch(torch.from_numpy(x.copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            all_inputs=[[upload(x) for x in fixture(i)] for i in range(33)]
            dummy=upload(np.zeros(228,dtype='float32'))
            with device_only(utils):
                for inputs in all_inputs:
                    packer.pack(inputs[5],inputs[6],inputs[7],inputs[4]);packer.expand(dummy);packer.fallback_flag()
                inputs=all_inputs[0];packed=packer.pack(inputs[5],inputs[6],inputs[7],inputs[4])
                solver.prepare_trace([*inputs[:4],*packed],device);solver.capture()
            report['state']='running';write_json(path,report)
            for spec,inputs in zip(c['cases'],all_inputs,strict=True):
                index=spec['case']
                with device_only(utils):packed=packer.pack(inputs[5],inputs[6],inputs[7],inputs[4])
                status=ttnn.to_torch(packer.status).numpy().ravel()
                if status[0]:raise ValueError('Original fixture unexpectedly overflowed')
                args=[*inputs[:4],*packed]
                for iteration in range(50):
                    with device_only(utils,allow_control_scalars=True):
                        out=solver(args);args[0]=out[0];done=utils.get_scalar_from_tensor(out[3])
                    if done:break
                with device_only(utils):expanded=packer.expand(out[1])
                actual={str(i):ttnn.to_torch(x).numpy().copy() for i,x in enumerate(out)}
                actual['expanded']=ttnn.to_torch(expanded).numpy().copy()
                file=f'newton-fixed-{index}.npz';np.savez(folder/file,**actual)
                row=dict(case=index,passed=False,contacts=int(status[1]),iterations=iteration+1,
                    file=file,output_sha256=digest(folder/file),done=bool(done),gradient_norm=float(actual['5']))
                report['last_attempt']=row;write_json(path,report)
                if not done:raise ValueError('Tracked device Newton did not converge within unchanged50iterations')
                with np.load(folder/f'case-{index}-reference.npz') as a:
                    error=float(abs(actual['0']-a['0']).max());np.testing.assert_allclose(actual['0'],a['0'],rtol=1e-4,atol=1e-2)
                    np.testing.assert_allclose(actual['expanded'],a['expanded'],rtol=1e-4,atol=1e-2)
                row.update(passed=True,cpu_acceleration_error=error);report['cases'].append(row);write_json(path,report)
                print('ACTIVE_ROWS_FIXED_NEWTON',index,row,flush=True)
            report.update(state='checked',passed=True,native_verified=True,graph_sha256=solver.graph_sha256)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                if 'solver' in locals() and solver.trace is not None:ttnn.release_trace(device,solver.trace)
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':native()
