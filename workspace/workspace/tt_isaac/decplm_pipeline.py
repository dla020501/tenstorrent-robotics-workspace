"""Export and verify dependency-partitioned dynamics for the real decPLM model.

Every stage is a dead-code-eliminated MJX Data update. The native runner keeps
the live Data leaves on the device between stages. CPU values are only used for
initialization and independent validation, never as intermediate replacements.
"""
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

from .storage import DATA, now, read_json, write_json, device_lock_path
from .generated_runtime import initialize_constants,device_only

DIRECTORY=DATA/'decplm'/'pipeline'
STAGES=('kinematics','com_pos','crb','factor_m','transmission',
        'fwd_velocity','fwd_actuation','fwd_acceleration')


def graph_directory(variant):
    if variant not in ('default','flat2d'):raise ValueError('Unknown dynamics variant')
    return DIRECTORY if variant=='default' else DIRECTORY/variant


def prepare(export=False,only=None,case=0,variant='default'):
    directory=graph_directory(variant)
    if not export and variant!='default':raise ValueError('Variants reuse the independent default CPU references')
    os.environ['JAX_PLATFORMS']='tt,cpu' if export else 'cpu'
    os.environ['TT_VISIBLE_DEVICES']='0'
    if export:
        tmp=directory/f'tmp-{os.getpid()}';tmp.mkdir(parents=True,exist_ok=True)
        os.environ['TMPDIR']=str(tmp)
        site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
    import jax
    import jax.numpy as jnp
    import mujoco
    from mujoco import mjx
    from mujoco.mjx._src import forward,smooth
    from .mjx_partition import DataStage
    lock=None
    if export:
        lock=device_lock_path().open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cpu=jax.devices('cpu')[0]
    if export:
        from .jax_linalg import install_tt_lowerings
        from .jax_mjx_compat import install
        install_tt_lowerings();install()
    DIRECTORY.mkdir(parents=True,exist_ok=True)
    reference_directory=DIRECTORY if case==0 else DIRECTORY/f'case{case}'
    reference_directory.mkdir(parents=True,exist_ok=True)
    m=mujoco.MjModel.from_binary_path(str(DATA/'decplm'/'scene-mjx.mjb'))
    initial=dict(np.load(DATA/'decplm'/'initial.npz'))
    initial={k:x.astype('float32') for k,x in initial.items()}
    if case:
        rng=np.random.default_rng(case)
        initial['qpos'][m.jnt_qposadr[m.jnt_type==3]]+=rng.uniform(-.05,.05,m.njnt-3)
        initial['qvel'][:]=rng.uniform(-.1,.1,m.nv)
    reference=mujoco.MjData(m)
    for key in ('qpos','qvel','ctrl'):getattr(reference,key)[:]=initial[key]
    mujoco.mj_forward(m,reference)
    if not export:
        np.savez(reference_directory/'mujoco-reference.npz',qacc_smooth=reference.qacc_smooth,
                 qfrc_smooth=reference.qfrc_smooth,qfrc_bias=reference.qfrc_bias,qfrc_actuator=reference.qfrc_actuator)
    with jax.default_device(cpu):
        model=mjx.put_model(m);state=mjx.make_data(m)
        state=state.replace(**{k:jnp.asarray(initial[k],dtype=jnp.float32) for k in ('qpos','qvel','ctrl')})
    leaves,tree=jax.tree_util.tree_flatten(state)
    if not export:
        np.savez(reference_directory/'initial.npz',**{str(i):np.asarray(x) for i,x in enumerate(leaves) if x.size})
    fields={id(x):name for name in state.__dataclass_fields__ for x in jax.tree_util.tree_leaves(getattr(state,name))}
    infos=[]
    for name in STAGES:
        fn=getattr(smooth,name,None) or getattr(forward,name)
        stage=DataStage(name,model,state,fn)
        stage.info['output_names']=[fields.get(id(leaves[i]),str(i)) for i in stage.outputs]
        if export and (only is None or name==only):
            from tt_jax import codegen_py
            values,_=jax.tree_util.tree_flatten(state)
            inputs=[jax.device_put(values[i],jax.devices('tt')[0]) for i in stage.inputs]
            print('EXPORT',name,stage.info,flush=True)
            codegen_py(stage.function,*inputs,
                       compiler_options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'},
                       export_path=str(directory/name))
        state=stage.run_cpu(state)
        if not export:
            values,_=jax.tree_util.tree_flatten(state)
            np.savez(reference_directory/f'{name}-reference.npz',**{str(i):np.asarray(values[i]) for i in stage.outputs})
        infos.append(stage.info)
        print('PREPARED',name,flush=True)
    filename='export-contract.json' if export else 'contract.json'
    write_json((directory if export else reference_directory)/filename,{'stages':infos,'checked_at':now(),'task_success':False,'case':case,
               'variant':variant,'model_sha256':hashlib.sha256((DATA/'decplm/scene-mjx.mjb').read_bytes()).hexdigest()})
    if lock:lock.close()


def run(only=None,case=0,variant='default'):
    directory=graph_directory(variant)
    os.environ['TT_VISIBLE_DEVICES']='0'
    import torch
    torch.set_num_threads(1)
    import ttnn
    contract=read_json(directory/'export-contract.json') or read_json(directory/'contract.json')
    reference_directory=DIRECTORY if case==0 else DIRECTORY/f'case{case}'
    report={'state':'running','passed':False,'task_success':False,'stages':[],
            'scope':'Original articulated model, without contact solve or integration','checked_at':now(),'case':case,
            'variant':variant,'model_sha256':hashlib.sha256((DATA/'decplm/scene-mjx.mjb').read_bytes()).hexdigest()}
    filename='component-pipeline-metal.json' if case==0 else f'component-pipeline-case{case}-metal.json'
    path=DATA/'decplm'/filename if variant=='default' else directory/f'native-case{case}.json'
    write_json(path,report)
    actual_directory=reference_directory if variant=='default' else directory/f'case{case}'
    actual_directory.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter();device=None
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            graph=directory/contract['stages'][0]['name']/'graph_0'
            sys.path.insert(0,str(graph));import utils
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            def upload(x):
                return ttnn.from_torch(torch.from_numpy(np.array(x)),dtype=ttnn.float32 if x.dtype.kind=='f' else ttnn.int32,
                                      layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            state={int(k):upload(v) for k,v in np.load(reference_directory/'initial.npz').items()}
            host_state={int(k):v for k,v in np.load(reference_directory/'initial.npz').items()}
            for item in contract['stages']:
                name=item['name'];reference=np.load(reference_directory/f'{name}-reference.npz')
                if only is not None and name!=only:
                    # Isolated stage diagnostics: explicit reference inputs, not a rollout.
                    host_state.update({int(k):v for k,v in reference.items()});continue
                graph=directory/name/'graph_0'
                spec=importlib.util.spec_from_file_location('decplm_stage_'+name,graph/'main.py')
                module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
                initialize_constants(module,utils)
                print('CONSTANTS_READY',name,time.perf_counter()-started,flush=True)
                inputs=[upload(host_state[i]) if only else ttnn.clone(state[i]) for i in item['input_leaves']]
                with device_only(utils):
                    outputs=module._main(inputs)
                actual=[ttnn.to_torch(x).numpy() for x in outputs]
                errors=[];passed=True;force_residual=None
                for index,a in zip(item['output_leaves'],actual):
                    b=reference[str(index)]
                    finite=bool(np.isfinite(a).all())
                    error=float(abs(a-b).max()) if finite else None
                    relative=float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1)) if finite else None
                    ok=finite and np.allclose(a,b,rtol=1e-4,atol=1e-4)
                    detail={'leaf':index,'max_abs_error':error,'relative_error':relative,'finite':finite}
                    if name=='fwd_acceleration' and index==98:
                        # Cancellation in tiny arm torques is amplified by the
                        # model's ~1.6e5 mass-matrix condition number. Use the
                        # independent double-precision C reference and force
                        # balance, as in decplm_components' existing gate.
                        expected=np.load(reference_directory/'mujoco-reference.npz')['qacc_smooth']
                        matrix=ttnn.to_torch(state[56]).numpy()
                        force_residual=float(np.linalg.norm(matrix@a-actual[0])/max(np.linalg.norm(actual[0]),1)) if finite else None
                        detail.update(mujoco_max_abs_error=float(abs(a-expected).max()) if finite else None,
                                      acceptance_reference='Independent MuJoCo C dynamics plus force balance')
                        ok=finite and np.allclose(a,expected,rtol=1e-4,atol=1e-2) and force_residual<1e-4
                    detail['passed']=bool(ok);errors.append(detail)
                    passed=passed and ok
                np.savez(actual_directory/f'{name}-actual.npz',**{str(i):a for i,a in zip(item['output_leaves'],actual)})
                entry={'name':name,'passed':bool(passed),'outputs':errors,'dynamic_cpu_readback_blocked':True,
                       'outputs_on_device':all(ttnn.is_tensor_storage_on_device(x) for x in outputs),
                       'graph_sha256':hashlib.sha256((graph/'main.py').read_bytes()).hexdigest()}
                if force_residual is not None:entry['relative_force_residual']=force_residual
                report['stages'].append(entry);write_json(path,report)
                print('STAGE',name,entry,flush=True)
                if not passed:raise AssertionError(f'{name}: NPU stage differs from reference')
                for i,x in zip(item['output_leaves'],outputs):
                    if i in state:ttnn.deallocate(state[i])
                    state[i]=x
                host_state.update({int(k):v for k,v in reference.items()})
            report.update(state='passed',passed=True,isolated_stage=only)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}')
            traceback.print_exc();raise
        finally:
            report.update(wall_seconds=time.perf_counter()-started,checked_at=now());write_json(path,report)
            if device is not None:ttnn.close_mesh_device(device)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','export','run'])
    parser.add_argument('--stage',choices=STAGES)
    parser.add_argument('--case',type=int,choices=range(3),default=0)
    parser.add_argument('--variant',choices=['default','flat2d'],default='default')
    args=parser.parse_args()
    if args.mode=='run':run(args.stage,args.case,args.variant)
    else:prepare(export=args.mode=='export',only=args.stage,case=args.case,variant=args.variant)


if __name__=='__main__':main()
