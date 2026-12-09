"""Full Newton/line-search solver diagnostics for the real model's fixture."""
import argparse
import fcntl
import importlib.util
import os
import site
import sys
import time
import traceback
import numpy as np
from .generated_runtime import initialize_constants,device_only
from .storage import DATA,now,read_json,write_json, device_lock_path

DIRECTORY=DATA/'decplm'/'solve'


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
    from mujoco.mjx._src import solver
    from .mjx_partition import DataStage
    from .jax_contact_solver import install
    cpu=jax.devices('cpu')[0];install()
    if export:
        from .jax_linalg import install_tt_lowerings
        install_tt_lowerings()
    m=mujoco.MjModel.from_binary_path(str(DATA/'decplm'/'scene-mjx.mjb'))
    d=mujoco.MjData(m);initial=np.load(DATA/'decplm'/'initial.npz')
    for key in ('qpos','qvel','ctrl'):getattr(d,key)[:]=initial[key]
    for _ in range(8):mujoco.mj_step(m,d)
    mujoco.mj_forward(m,d)
    with jax.default_device(cpu):model=mjx.put_model(m);state=mjx.put_data(m,d)
    stage=DataStage('solve',model,state,solver.solve)
    leaves,_=jax.tree_util.tree_flatten(state)
    qacc_leaf=next(i for i,x in enumerate(leaves) if x is state.qacc)
    info={**stage.info,'qacc_leaf':qacc_leaf}
    report={'component':'full-contact-solve','passed':False,'task_success':False,'state':'running','checked_at':now(),
            'scope':'Newton and line search on independent CPU reference fixture; not an integrated NPU rollout'}
    path=DATA/'decplm'/('component-solve-export.json' if export else 'component-solve-cpu.json');write_json(path,report)
    started=time.perf_counter()
    try:
        if export:
            from tt_jax import codegen_py
            inputs=[jax.device_put(leaves[i],jax.devices('tt')[0]) for i in stage.inputs]
            print('EXPORT',info,flush=True)
            (DIRECTORY/'graph.mlir').write_text(jax.jit(stage.function,backend='tt').lower(*inputs).as_text())
            codegen_py(stage.function,*inputs,compiler_options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'},
                       export_path=str(DIRECTORY/'codegen'))
            write_json(DIRECTORY/'contract.json',info);report['state']='exported'
        else:
            np.savez(DIRECTORY/'inputs.npz',**{str(i):np.asarray(leaves[i]) for i in stage.inputs})
            print('REFERENCE_START',info,flush=True)
            result=stage.run_cpu(state)
            values,_=jax.tree_util.tree_flatten(result)
            np.savez(DIRECTORY/'reference.npz',**{str(i):np.asarray(values[i]) for i in stage.outputs})
            error=float(abs(np.asarray(result.qacc)-d.qacc).max())
            report['c_acceleration_max_error']=error
            assert np.allclose(result.qacc,d.qacc,rtol=1e-4,atol=1e-2),error
            report.update(state='passed',passed=True)
            print('REFERENCE',error,flush=True)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}')
        traceback.print_exc();raise
    finally:
        report.update(wall_seconds=time.perf_counter()-started,checked_at=now());write_json(path,report)
        if lock:lock.close()


def run():
    os.environ['TT_VISIBLE_DEVICES']='0'
    import torch
    torch.set_num_threads(1)
    import ttnn
    graph=DIRECTORY/'codegen'/'graph_0';sys.path.insert(0,str(graph));import utils
    spec=importlib.util.spec_from_file_location('decplm_full_solve',graph/'main.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    report={'component':'full-contact-solve','runtime':'0.79.0','passed':False,'state':'running','task_success':False,
            'scope':'Reference-fixture Newton/line-search solve, not integrated NPU task rollout','checked_at':now()}
    path=DATA/'decplm'/'component-solve-metal.json';write_json(path,report)
    started=time.perf_counter();device=None
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            initialize_constants(module,utils)
            source=np.load(DIRECTORY/'inputs.npz');contract=read_json(DIRECTORY/'contract.json')
            inputs=[ttnn.from_torch(torch.from_numpy(source[str(i)]),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
                    for i in contract['input_leaves']]
            print('READY',time.perf_counter()-started,flush=True)
            with device_only(utils,allow_control_scalars=True) as control_reads:outputs=module._main(inputs)
            actual=[ttnn.to_torch(x).numpy() for x in outputs];reference=np.load(DIRECTORY/'reference.npz')
            cases=[]
            for i,a in zip(contract['output_leaves'],actual):
                b=reference[str(i)];finite=bool(np.isfinite(a).all())
                error=float(abs(a.astype('float64')-b).max()) if finite else None
                passed=finite and np.allclose(a,b,rtol=1e-4,atol=1e-2)
                cases.append({'leaf':i,'max_error':error,'finite':finite,'passed':bool(passed)})
            np.savez(DIRECTORY/'actual.npz',**{str(i):a for i,a in zip(contract['output_leaves'],actual)})
            report.update(outputs=cases,control_scalar_readbacks=len(control_reads),cpu_physics_readback_blocked=True,
                          outputs_on_device=all(ttnn.is_tensor_storage_on_device(x) for x in outputs))
            assert all(x['passed'] for x in cases),cases
            report.update(state='passed',passed=True);print('PASS',cases,flush=True)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}')
            traceback.print_exc();raise
        finally:
            report.update(wall_seconds=time.perf_counter()-started,checked_at=now());write_json(path,report)
            if device is not None:ttnn.close_mesh_device(device)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['reference','export','run']);args=parser.parse_args()
    if args.mode=='run':run()
    else:prepare(args.mode=='export')
