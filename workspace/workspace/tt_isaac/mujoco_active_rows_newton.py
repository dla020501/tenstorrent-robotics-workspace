"""Original elliptic Newton on packed contacts; export/native component only."""
import argparse
import fcntl
import os
from pathlib import Path
import site
import sys
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed
from .mujoco_active_rows_reference import directory,checked as cpu_checked,program


def sources():
    c=cpu_checked()
    paths=[Path(__file__),directory()/'reference.json',ROOT/'tt_isaac/jax_linalg.py',ROOT/'tt_isaac/jax_mjx_compat.py']
    return {**c['sources_sha256'],**{str(p):digest(p) for p in paths}}


def export():
    c=cpu_checked();folder=directory();path=folder/'export.json'
    if path.exists():raise FileExistsError('Preserve packed Newton graph export')
    os.environ.update(TT_VISIBLE_DEVICES='0',JAX_PLATFORMS='tt,cpu')
    temporary=folder/f'tmp-export-{os.getpid()}';temporary.mkdir();os.environ['TMPDIR']=str(temporary)
    site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
    report=dict(state='initializing',passed=False,pid=os.getpid(),sources_sha256=sources(),started_at=now())
    write_json(folder/'build-newton.json',report)
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import jax
            import mujoco
            from mujoco import mjx
            from .jax_linalg import install_tt_lowerings
            from .jax_mjx_compat import install
            cpu=jax.devices('cpu')[0];install_tt_lowerings();install()
            with jax.default_device(cpu):
                model=mjx.put_model(mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb')))
                function=program(model)
                with np.load(folder/'case-0-inputs.npz') as a:values=[jax.device_put(a[str(i)],cpu) for i in range(8)]
            from tt_jax import codegen_py
            report['state']='exporting';write_json(folder/'build-newton.json',report)
            codegen_py(function,*[jax.device_put(v,jax.devices('tt')[0]) for v in values],
                compiler_options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'},
                export_path=str(folder/'newton/codegen'))
            report.update(state='exported',passed=True,graph_sha256=digest(folder/'newton/codegen/graph_0/main.py'),
                reference_sha256=digest(folder/'reference.json'),native_verified=False,connected_physics_verified=False,task_success=False)
            write_json(path,report)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:write_json(folder/'build-newton.json',{**report,'checked_at':now()})
    return report


def checked_export():
    c=read_json(directory()/'export.json',{})
    if (not c.get('passed') or c.get('sources_sha256')!=sources()
        or c.get('reference_sha256')!=digest(directory()/'reference.json')
        or c.get('graph_sha256')!=digest(directory()/'newton/codegen/graph_0/main.py')):
        raise ValueError('Current packed Newton graph export required')
    return c


def native_sources():
    e=checked_export()
    from .mujoco_active_rows_device import checked
    p=checked();paths=[ROOT/'tt_isaac/mujoco_active_rows_runtime.py',directory()/'export.json',directory()/'device-contract.json']
    paths.extend((directory()/'newton/codegen/graph_0/tensors').glob('*'))
    return {**e['sources_sha256'],**p['sources_sha256'],**{str(p):digest(p) for p in paths if p.is_file()}}


def native():
    e=checked_export();c=cpu_checked();folder=directory();path=folder/'native-newton.json'
    p=read_json(folder/'native-pack.json',{})
    if not p.get('passed') or p.get('state')!='checked' or len(p.get('cases',[]))!=37:raise ValueError('All exact physical pack/overflow witnesses required')
    if path.exists():raise FileExistsError('Preserve packed Newton native attempt')
    os.environ['TT_VISIBLE_DEVICES']='0';device=None
    report=dict(state='initializing',passed=False,pid=os.getpid(),device=0,cases=[],sources_sha256=native_sources(),
        export_sha256=digest(folder/'export.json'),pack_sha256=digest(folder/'native-pack.json'),native_verified=False,
        physics_cpu_fallback=False,connected_physics_verified=False,speedup_verified=False,task_success=False,started_at=now())
    with device_lock_path().open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            write_json(path,report);import torch,ttnn
            from .generated_runtime import device_only
            from .decplm_world import Program
            from .mujoco_active_rows_runtime import DeviceActiveRows
            from .mujoco_active_rows_device import fixture
            torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            packer=DeviceActiveRows(device,utils);solver=Program(folder/'newton/codegen/graph_0',utils)
            def upload(x):return ttnn.from_torch(torch.from_numpy(x.copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            for spec in c['cases']:
                index=spec['case'];values=fixture(index);inputs=[upload(x) for x in values]
                with device_only(utils):packed=packer.pack(inputs[5],inputs[6],inputs[7],inputs[4])
                status=ttnn.to_torch(packer.status).numpy().ravel()
                if status[0]:raise ValueError('Original reference unexpectedly overflowed')
                args=[*inputs[:4],*packed]
                if index==0:
                    with device_only(utils):solver.prepare_trace(args,device);solver.capture()
                for iteration in range(50):
                    with device_only(utils,allow_control_scalars=True):
                        out=solver(args);args[0]=out[0];done=utils.get_scalar_from_tensor(out[3])
                    if done:break
                else:raise ValueError('Packed device Newton did not converge within original50iterations')
                with device_only(utils):expanded=packer.expand(out[1])
                actual={str(i):ttnn.to_torch(x).numpy().copy() for i,x in enumerate(out)}
                actual['expanded']=ttnn.to_torch(expanded).numpy().copy()
                file=f'newton-{index}.npz';np.savez(folder/file,**actual)
                with np.load(folder/f'case-{index}-reference.npz') as a:
                    error=float(abs(actual['0']-a['0']).max())
                    np.testing.assert_allclose(actual['0'],a['0'],rtol=1e-4,atol=1e-2)
                    np.testing.assert_allclose(actual['expanded'],a['expanded'],rtol=1e-4,atol=1e-2)
                row=dict(case=index,passed=True,contacts=int(status[1]),iterations=iteration+1,cpu_acceleration_error=error,
                    file=file,output_sha256=digest(folder/file));report['cases'].append(row);report['state']='running';write_json(path,report)
                print('ACTIVE_ROWS_NATIVE_NEWTON',index,row,flush=True)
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


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('export','native'));args=p.parse_args();{'export':export,'native':native}[args.mode]()
