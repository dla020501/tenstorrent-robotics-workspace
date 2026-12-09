"""Batched-backtracking Newton solver diagnostic, with explicit scalar dispatch."""
import argparse
import fcntl
import importlib.util
import os
import site
import sys
import time
import traceback
import numpy as np
from .generated_runtime import device_only,initialize_constants
from .storage import DATA,now,read_json,write_json, device_lock_path

DIRECTORY=DATA/'decplm'/'newton'


def prepare(export=False):
    DIRECTORY.mkdir(parents=True,exist_ok=True)
    os.environ['TT_VISIBLE_DEVICES']='0';os.environ['JAX_PLATFORMS']='tt,cpu' if export else 'cpu'
    lock=None
    if export:
        tmp=DIRECTORY/f'tmp-{os.getpid()}';tmp.mkdir(exist_ok=True);os.environ['TMPDIR']=str(tmp)
        site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
        lock=device_lock_path().open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    import jax
    import mujoco
    from mujoco import mjx
    from mujoco.mjx._src import constraint
    from .decplm_reference import complete_contact_metadata
    from .jax_newton import iteration
    cpu=jax.devices('cpu')[0]
    if export:
        from .jax_linalg import install_tt_lowerings
        install_tt_lowerings()
    m=mujoco.MjModel.from_binary_path(str(DATA/'decplm'/'scene-mjx.mjb'))
    d=mujoco.MjData(m);initial=np.load(DATA/'decplm'/'initial.npz')
    for key in ('qpos','qvel','ctrl'):getattr(d,key)[:]=initial[key]
    for _ in range(8):mujoco.mj_step(m,d)
    mujoco.mj_forward(m,d)
    with jax.default_device(cpu):
        model=mjx.put_model(m);state=complete_contact_metadata(model,mjx.put_data(m,d))
        state=jax.jit(lambda data:constraint.make_constraint(model,data),backend='cpu')(state)
    def function(a,mass,force,free_acc,friction,jac,weight,target):
        data=state.replace(qM=mass,qfrc_smooth=force,qacc_smooth=free_acc,
                           contact=state.contact.replace(friction=friction),efc_J=jac,efc_D=weight,efc_aref=target)
        return iteration(model,data,a)
    inputs=[state.qacc_smooth,state.qM,state.qfrc_smooth,state.qacc_smooth,state.contact.friction,state.efc_J,state.efc_D,state.efc_aref]
    report={'component':'contact-newton-iteration','passed':False,'state':'running','task_success':False,'checked_at':now(),
            'scope':'Reference-fixture full contact solve with batched halving line search; no task rollout'}
    path=DATA/'decplm'/('component-newton-export.json' if export else 'component-newton-cpu.json');write_json(path,report)
    started=time.perf_counter()
    try:
        if export:
            from tt_jax import codegen_py
            print('EXPORT',flush=True)
            codegen_py(function,*[jax.device_put(x,jax.devices('tt')[0]) for x in inputs],
                       compiler_options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'},export_path=str(DIRECTORY/'codegen'))
            report.update(state='exported')
        else:
            compiled=jax.jit(function,backend='cpu')
            for case in range(3):
                values=list(inputs)
                if case:values[0]=values[0].at[0].add(25.)
                if case==2:
                    # Sustained friction, not only a transient Newton trial:
                    # apply a real lateral force to the independently simulated
                    # payload while retaining its physical reference pose.
                    payload=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'payload')
                    d.xfrc_applied[payload,0]=25.;mujoco.mj_forward(m,d)
                    with jax.default_device(cpu):
                        forced=complete_contact_metadata(model,mjx.put_data(m,d))
                        forced=jax.jit(lambda data:constraint.make_constraint(model,data),backend='cpu')(forced)
                    values=[forced.qacc_smooth,forced.qM,forced.qfrc_smooth,forced.qacc_smooth,
                            forced.contact.friction,forced.efc_J,forced.efc_D,forced.efc_aref]
                np.savez(DIRECTORY/f'inputs-{case}.npz',**{str(i):np.asarray(x) for i,x in enumerate(values)})
                for step in range(m.opt.iterations):
                    result=compiled(*values);values[0]=result[0]
                    if int(np.asarray(result[3])):break
                else:raise AssertionError('Newton reference did not converge')
                error=float(abs(np.asarray(result[0])-d.qacc).max())
                norm=float(np.asarray(result[5]))
                print('CASE',case,'iterations',step+1,'qacc_error',error,'gradient_norm',norm,flush=True)
                assert np.allclose(result[0],d.qacc,rtol=1e-4,atol=1e-2),error
                assert norm/max(np.linalg.norm(d.qfrc_smooth),1)<1e-4,norm
                np.savez(DIRECTORY/f'reference-{case}.npz',**{str(i):np.asarray(x) for i,x in enumerate(result)},c_qacc=d.qacc)
            report.update(state='passed',passed=True,verified_cases=3,external_force_case_newtons=25)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');traceback.print_exc();raise
    finally:
        report.update(wall_seconds=time.perf_counter()-started,checked_at=now());write_json(path,report)
        if lock:lock.close()


def run():
    os.environ['TT_VISIBLE_DEVICES']='0'
    import torch
    torch.set_num_threads(1)
    import ttnn
    graph=DIRECTORY/'codegen'/'graph_0';sys.path.insert(0,str(graph));import utils
    spec=importlib.util.spec_from_file_location('decplm_newton_generated',graph/'main.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    report={'component':'contact-newton-iteration','runtime':'0.79.0','passed':False,'state':'running','task_success':False,'cases':[],
            'scope':'Reference-fixture full contact solve, no integration or task rollout','checked_at':now()}
    path=DATA/'decplm'/'component-newton-metal.json';write_json(path,report)
    started=time.perf_counter();device=None
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            initialize_constants(module,utils)
            for case in range(read_json(DATA/'decplm'/'component-newton-cpu.json')['verified_cases']):
                source=np.load(DIRECTORY/f'inputs-{case}.npz')
                values=[ttnn.from_torch(torch.from_numpy(source[str(i)]),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device) for i in range(8)]
                with device_only(utils,allow_control_scalars=True) as flags:
                    for step in range(150):
                        inputs=[ttnn.to_layout(ttnn.clone(x),ttnn.ROW_MAJOR_LAYOUT) for x in values]
                        outputs=module._main(inputs)
                        old=values[0];values[0]=ttnn.clone(outputs[0]);ttnn.deallocate(old)
                        done=utils.get_scalar_from_tensor(outputs[3])
                        print('ITERATION',case,step+1,'done',done,flush=True)
                        if done:break
                    else:raise AssertionError('NPU Newton solve did not converge in 150 iterations')
                actual=[ttnn.to_torch(x).numpy() for x in outputs]
                reference=np.load(DIRECTORY/f'reference-{case}.npz')
                finite=all(np.isfinite(x).all() for x in actual)
                error=float(abs(actual[0]-reference['c_qacc']).max()) if finite else None
                residual=float(actual[5].reshape(-1)[0]/max(np.linalg.norm(source['2']),1)) if finite else None
                passed=finite and np.allclose(actual[0],reference['c_qacc'],rtol=1e-4,atol=1e-2) and residual<1e-4
                report['cases'].append({'case':case,'iterations':step+1,'control_flag_readbacks':len(flags),
                     'c_acceleration_max_error':error,'relative_gradient_residual':residual,'passed':bool(passed),
                     'cpu_physics_readback_blocked':True,'outputs_on_device':all(ttnn.is_tensor_storage_on_device(x) for x in outputs)})
                np.savez(DIRECTORY/f'actual-{case}.npz',**{str(i):x for i,x in enumerate(actual)})
                write_json(path,report);assert passed,report['cases'][-1]
            report.update(state='passed',passed=True)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');traceback.print_exc();raise
        finally:
            report.update(wall_seconds=time.perf_counter()-started,checked_at=now());write_json(path,report)
            if device is not None:ttnn.close_mesh_device(device)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['reference','export','run']);args=parser.parse_args()
    if args.mode=='run':run()
    else:prepare(args.mode=='export')
