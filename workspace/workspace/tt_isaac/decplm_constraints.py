"""Full-model contact Jacobian/constraint diagnostics on reference fixtures."""
import argparse
import fcntl
import importlib.util
import hashlib
import os
import site
import sys
import time
import traceback

import numpy as np
from .generated_runtime import initialize_constants,device_only
from .storage import DATA,now,read_json,write_json, device_lock_path

DIRECTORY=DATA/'decplm'/'constraints'


def prepare(export=False,part='constraints',variant='default'):
    global DIRECTORY
    DIRECTORY=DATA/'decplm'/part
    if variant not in ('default','flat2d') or (variant!='default' and part!='implicit'):
        raise ValueError('Only implicit supports the flat2d dynamics variant')
    if not export and variant!='default':raise ValueError('Variants reuse the independent default CPU references')
    if variant!='default':DIRECTORY=DIRECTORY/variant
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
    from mujoco.mjx._src import constraint,forward
    from .mjx_partition import DataStage
    cpu=jax.devices('cpu')[0]
    if export:
        from .jax_linalg import install_tt_lowerings
        from .jax_mjx_compat import install
        install_tt_lowerings();install()
    m=mujoco.MjModel.from_binary_path(str(DATA/'decplm'/'scene-mjx.mjb'))
    d=mujoco.MjData(m);initial=np.load(DATA/'decplm'/'initial.npz')
    for key in ('qpos','qvel','ctrl'):getattr(d,key)[:]=initial[key]
    for _ in range(8):mujoco.mj_step(m,d)
    mujoco.mj_forward(m,d)
    with jax.default_device(cpu):model=mjx.put_model(m);state=mjx.put_data(m,d)
    from .decplm_reference import complete_contact_metadata
    with jax.default_device(cpu):state=complete_contact_metadata(model,state)
    function=constraint.make_constraint if part=='constraints' else forward.implicit
    stage=DataStage(part,model,state,function)
    leaves,_=jax.tree_util.tree_flatten(state)
    report={'component':part,'task_success':False,'passed':False,'state':'running','checked_at':now(),
            'scope':part+' from independent C reference fixture; no full NPU rollout',
            'active_c_constraint_rows':int(d.nefc),'fixed_constraint_rows':int(state.nefc)}
    if export:
        from tt_jax import codegen_py
        inputs=[jax.device_put(leaves[i],jax.devices('tt')[0]) for i in stage.inputs]
        print('EXPORT',stage.info,flush=True)
        path=DATA/'decplm'/f'component-{part}-export.json' if variant=='default' else DIRECTORY/'export.json'
        write_json(path,report)
        try:
            codegen_py(stage.function,*inputs,compiler_options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'},
                       export_path=str(DIRECTORY/'codegen'))
            write_json(DIRECTORY/'contract.json',stage.info)
            report.update(state='exported')
        except BaseException as error:
            report.update(state='failed',error=str(error));raise
        finally:write_json(path,report)
    else:
        np.savez(DIRECTORY/'inputs.npz',**{str(i):np.asarray(leaves[i]) for i in stage.inputs})
        result=stage.run_cpu(state)
        values,_=jax.tree_util.tree_flatten(result)
        np.savez(DIRECTORY/'reference.npz',**{str(i):np.asarray(values[i]) for i in stage.outputs})
        if part=='constraints':
            active=np.any(np.asarray(state.efc_J)!=0,axis=1)
            error=float(abs(np.asarray(result.efc_J)[active]-np.asarray(state.efc_J)[active]).max())
            assert np.allclose(np.asarray(result.efc_J)[active],np.asarray(state.efc_J)[active],rtol=1e-4,atol=1e-4),error
            assert np.allclose(np.asarray(result.efc_D)[active],np.asarray(state.efc_D)[active],rtol=1e-4,atol=1e-4)
            assert np.allclose(np.asarray(result.efc_aref)[active],np.asarray(state.efc_aref)[active],rtol=1e-4,atol=1e-4)
            report['max_c_active_jacobian_error']=error
        else:
            mujoco.mj_step(m,d)
            error=float(abs(np.asarray(result.qpos)-d.qpos).max())
            assert np.allclose(result.qpos,d.qpos,rtol=1e-4,atol=1e-4),error
            assert np.allclose(result.qvel,d.qvel,rtol=1e-4,atol=1e-4)
            report.update(max_c_position_error=error,max_c_velocity_error=float(abs(np.asarray(result.qvel)-d.qvel).max()))
        report.update(state='reference_ready',passed=True)
        write_json(DIRECTORY/'reference.json',report)
        print('REFERENCE',error,flush=True)
    if lock:lock.close()


def run(part='constraints',variant='default'):
    global DIRECTORY
    DIRECTORY=DATA/'decplm'/part
    if variant not in ('default','flat2d') or (variant!='default' and part!='implicit'):
        raise ValueError('Only implicit supports the flat2d dynamics variant')
    reference_directory=DIRECTORY
    if variant!='default':DIRECTORY=DIRECTORY/variant
    os.environ['TT_VISIBLE_DEVICES']='0'
    import torch
    torch.set_num_threads(1)
    import ttnn
    graph=DIRECTORY/'codegen'/'graph_0';sys.path.insert(0,str(graph));import utils
    spec=importlib.util.spec_from_file_location('decplm_constraints',graph/'main.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    report={**read_json(reference_directory/'reference.json'),'runtime':'0.79.0','state':'running','passed':False,'outputs':[],
            'variant':variant,'graph_sha256':hashlib.sha256((graph/'main.py').read_bytes()).hexdigest(),
            'model_sha256':hashlib.sha256((DATA/'decplm/scene-mjx.mjb').read_bytes()).hexdigest()}
    path=DATA/'decplm'/f'component-{part}-metal.json' if variant=='default' else DIRECTORY/'native.json'
    write_json(path,report)
    started=time.perf_counter();device=None
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            initialize_constants(module,utils)
            source=np.load(reference_directory/'inputs.npz');contract=read_json(DIRECTORY/'contract.json')
            inputs=[]
            for i in contract['input_leaves']:
                value=source[str(i)]
                dtype=ttnn.int32 if value.dtype.kind in 'iu' else ttnn.float32
                inputs.append(ttnn.from_torch(torch.from_numpy(value),dtype=dtype,layout=ttnn.ROW_MAJOR_LAYOUT,device=device))
            print('READY',time.perf_counter()-started,flush=True)
            with device_only(utils):outputs=module._main(inputs)
            actual=[ttnn.to_torch(x).numpy() for x in outputs];reference=np.load(reference_directory/'reference.npz')
            np.savez(DIRECTORY/'actual.npz',**{str(i):a for i,a in zip(contract['output_leaves'],actual)})
            for index,a in zip(contract['output_leaves'],actual):
                b=reference[str(index)];finite=bool(np.isfinite(a).all())
                error=float(abs(a.astype('float64')-b).max()) if finite else None
                passed=finite and np.allclose(a,b,rtol=1e-4,atol=1e-4)
                report['outputs'].append({'leaf':index,'max_error':error,'finite':finite,'passed':bool(passed)})
                print('OUTPUT',index,error,passed,flush=True)
            report.update(dynamic_cpu_readback_blocked=True,outputs_on_device=all(ttnn.is_tensor_storage_on_device(x) for x in outputs))
            assert all(x['passed'] for x in report['outputs']),report['outputs']
            report.update(state='passed',passed=True)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}')
            traceback.print_exc();raise
        finally:
            report.update(wall_seconds=time.perf_counter()-started,checked_at=now());write_json(path,report)
            if device is not None:ttnn.close_mesh_device(device)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['reference','export','run'])
    parser.add_argument('--part',choices=['constraints','implicit'],default='constraints')
    parser.add_argument('--variant',choices=['default','flat2d'],default='default');args=parser.parse_args()
    if args.mode=='run':run(args.part,args.variant)
    else:prepare(args.mode=='export',args.part,args.variant)
