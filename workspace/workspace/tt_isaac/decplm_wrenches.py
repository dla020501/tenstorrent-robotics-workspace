"""Full-model force transport/forward-dynamics gates for interval wrenches."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import site
import sys

import numpy as np

from .storage import DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .jax_external_wrenches import POLICY


def sources():
    from .decplm_parameter_core import MOVING,FINETUNE
    paths=[Path(__file__),Path(__file__).with_name('jax_external_wrenches.py'),
        Path(__file__).with_name('decplm_interval_events.py'),MOVING,FINETUNE]
    upstream=DATA/'decplm/interval-wrenches/upstream-v2.1.1'
    paths.extend(upstream/name for name in ('sources.json','events.py','event_manager.py','rigid_object.py','articulation.py','manager_based_rl_env.py'))
    return {str(p):digest(p) for p in paths}


def reference():
    os.environ['JAX_PLATFORMS']='cpu'
    import jax
    import mujoco
    from mujoco import mjx
    from mujoco.mjx._src import forward
    from .jax_external_wrenches import transform
    from .mjx_parameter_partition import ParameterizedStage
    from .decplm_parameter_native import checked_reference
    from .decplm_parameter_core import case_models,FIELDS
    from .decplm_interval_events import specification
    root,core,core_reference=checked_reference();directory=root/'interval-wrenches'
    base=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'));models,_=case_models(base)
    stage=ParameterizedStage('fwd_acceleration',mjx.put_model(base),mjx.make_data(base),forward.fwd_acceleration,FIELDS)
    expected=next(i for i in core_reference['stages'] if i['name']=='fwd_acceleration')
    if json.loads(json.dumps(stage.info))!= {key:expected[key] for key in stage.info}:raise ValueError('Mutable forward acceleration ABI changed')
    native_info=next(i for i in read_json(core/'batch1/contract.json')['stages'] if i['name']=='fwd_acceleration')
    names=read_json(root/'runtime/schema.json')['names'];terms=specification(base)
    xfrc_index=next(i for i,v in enumerate(stage.info['inputs']) if v.get('data_leaf')==names['xfrc_applied'])
    fn=jax.jit(transform);acceleration=jax.jit(stage.function);rng=np.random.default_rng(842)
    report={'state':'checking','passed':False,'policy':POLICY,'task_success':False,'cases':[],
        'model_sha256':digest(root/'scene-mjx.mjb'),'source_sha256':sources(),
        'core_contract_sha256':digest(core/'batch1/contract.json'),'source_terms':terms,
        'input_selection':native_info['source_input_selection'],
        'native_xfrc_input':next(i for i,v in enumerate(native_info['inputs']) if v.get('data_leaf')==names['xfrc_applied']),
        'output_leaves':native_info['output_leaves'],'qacc_leaf':names['qacc_smooth'],'smooth_leaf':names['qfrc_smooth'],
        'original_domain_randomization_verified':False,'interval_event_runtime_verified':False,
        'scope':'Original complete54body scene; local wrench rotation and independent C generalized force/forward acceleration, not task execution or PhysX equivalence'}
    path=directory/'reference.json';write_json(path,report)
    try:
        for case,m in enumerate(models):
            d=mujoco.MjData(m)
            with np.load(core/f'independent-{case}.npz') as a:
                d.qpos[:]=a['qpos'];d.qvel[:]=a['qvel'];d.ctrl[:]=a['ctrl']
            mujoco.mj_forward(m,d);mass=np.empty((m.nv,m.nv));mujoco.mj_fullM(m,mass,d.qM)
            with np.load(core/f'kinematics-reference-{case}.npz') as a:xmat=a[str(names['xmat'])].copy()
            with np.load(core/f'fwd_acceleration-inputs-{case}.npz') as a:initial=[a[str(i)].copy() for i in range(len(stage.info['inputs']))]
            for variant in range(3):
                local=np.zeros((m.nbody,6),dtype='float32')
                if variant==1:
                    for term in terms:
                        ids=term['body_ids'];local[ids,:3]=rng.uniform(*term['force_range'],(len(ids),3))
                elif variant==2:local[1:]=rng.uniform(-2.,2.,(m.nbody-1,6))
                world=np.stack([d.xmat[i].reshape(3,3)@local[i,:3] for i in range(m.nbody)])
                torque=np.stack([d.xmat[i].reshape(3,3)@local[i,3:] for i in range(m.nbody)])
                oracle=np.concatenate((world,torque),axis=1)
                actual=np.asarray(fn(xmat,local)[0]);np.testing.assert_allclose(actual,oracle,rtol=1e-5,atol=1e-6)
                added=np.zeros(m.nv)
                for body in range(1,m.nbody):mujoco.mj_applyFT(m,d,world[body],torque[body],d.xipos[body],body,added)
                smooth=d.qfrc_smooth+added
                inputs=[value.copy() for value in initial];inputs[xfrc_index]=actual
                outputs=acceleration(*inputs);result=dict(zip(stage.info['output_leaves'],outputs))
                np.testing.assert_allclose(result[names['qfrc_smooth']],smooth,rtol=1e-4,atol=1e-4)
                residual=float(np.linalg.norm(mass@np.asarray(result[names['qacc_smooth']])-smooth)/max(1.,np.linalg.norm(smooth)))
                if residual>=1e-4:raise AssertionError(('Independent C wrench force balance',residual))
                filename=f'case-{case}-{variant}.npz'
                np.savez(directory/filename,xmat=xmat,local_wrench=local,world_reference=oracle,
                    independent_mass=mass,independent_smooth=smooth,
                    **{'input.'+str(i):inputs[j] for i,j in enumerate(native_info['source_input_selection'])},
                    **{'output.'+str(i):np.asarray(result[i]) for i in native_info['output_leaves']})
                item={'case':case,'variant':variant,'file':filename,'independent_force_balance_relative_residual':residual,'passed':True}
                report['cases'].append(item);write_json(path,report);print('CPU_BODY_WRENCH',item,flush=True)
        report.update(state='checked',passed=True,fixtures_sha256={c['file']:digest(directory/c['file']) for c in report['cases']})
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    return report


def checked_reference():
    directory=DATA/'decplm/interval-wrenches';reference=read_json(directory/'reference.json',{})
    if not (reference.get('passed') and reference.get('policy')==POLICY and len(reference.get('cases',[]))==12
            and reference.get('source_sha256')==sources()
            and reference.get('model_sha256')==digest(DATA/'decplm/scene-mjx.mjb')
            and reference.get('core_contract_sha256')==digest(DATA/'decplm/parameterized-core/batch1/contract.json')):
        raise ValueError('Require current full-scene independent CPU wrench gates')
    for name,sha in reference['fixtures_sha256'].items():
        if Path(name).name!=name or digest(directory/name)!=sha:raise ValueError('Wrench fixture changed: '+name)
    return directory,reference


def export():
    directory,reference=checked_reference();temporary=directory/f'tmp-{os.getpid()}';temporary.mkdir(exist_ok=True)
    os.environ.update(TT_VISIBLE_DEVICES='0',JAX_PLATFORMS='tt,cpu',TMPDIR=str(temporary))
    site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
    from .jax_external_wrenches import transform
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        import jax
        from tt_jax import codegen_py
        from .jax_linalg import install_tt_lowerings
        jax.devices('cpu');install_tt_lowerings()
        with np.load(directory/reference['cases'][0]['file']) as a:values=[a['xmat'].copy(),a['local_wrench'].copy()]
        codegen_py(transform,*[jax.device_put(v,jax.devices('tt')[0]) for v in values],
            compiler_options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'},export_path=str(directory/'codegen'))
        contract={'state':'exported','policy':POLICY,'reference_sha256':digest(directory/'reference.json'),
            'graph_sha256':digest(directory/'codegen/graph_0/main.py'),'source_sha256':sources(),'checked_at':now()}
        write_json(directory/'contract.json',contract)
    return contract


def native():
    os.environ['TT_VISIBLE_DEVICES']='0'
    directory,reference=checked_reference();contract=read_json(directory/'contract.json',{})
    if not (contract.get('state')=='exported' and contract.get('reference_sha256')==digest(directory/'reference.json')
            and contract.get('source_sha256')==sources() and contract.get('graph_sha256')==digest(directory/'codegen/graph_0/main.py')):
        raise ValueError('Native wrench graph/CPU contract changed')
    from .decplm_parameter_world import validated_contracts
    core,_=validated_contracts();info=next(i for i in core['stages'] if i['name']=='fwd_acceleration')
    import torch,ttnn
    from .decplm_world import Program
    from .generated_runtime import device_only,RUNTIME_AUDIT_VERSION
    sys.path.insert(0,str(directory/'codegen/graph_0'));import utils
    torch.set_num_threads(1);device=None
    report={'state':'checking','passed':False,'policy':POLICY,'cases':[],
        'graph_sha256':contract['graph_sha256'],'reference_sha256':contract['reference_sha256'],
        'core_graph_sha256':info['graph_sha256'],'physics_cpu_fallback':False,'runtime_audit_version':RUNTIME_AUDIT_VERSION,
        'original_domain_randomization_verified':False,'interval_event_runtime_verified':False,'task_success':False}
    path=directory/'native.json';write_json(path,report)
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            wrench=Program(directory/'codegen/graph_0',utils)
            acceleration=Program(DATA/'decplm/parameterized-core/batch1/fwd_acceleration/codegen/graph_0',utils)
            def upload(v):return ttnn.from_torch(torch.from_numpy(np.asarray(v,dtype='float32').copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            for case in reference['cases']:
                with np.load(directory/case['file']) as a:source={key:a[key].copy() for key in a.files}
                inputs=[upload(source['input.'+str(i)]) for i in range(len(info['inputs']))]
                values=[upload(source['xmat']),upload(source['local_wrench'])]
                with device_only(utils) as reads:
                    applied=wrench(values)[0];inputs[reference['native_xfrc_input']]=applied
                    outputs=acceleration(inputs)
                if reads:raise AssertionError('Wrench transport/forward acceleration read back CPU tensor values')
                actual=ttnn.to_torch(applied).numpy().copy();np.testing.assert_allclose(actual,source['world_reference'],rtol=1e-5,atol=1e-6)
                result={i:ttnn.to_torch(v).numpy().copy() for i,v in zip(info['output_leaves'],outputs)}
                np.testing.assert_allclose(result[reference['smooth_leaf']],source['independent_smooth'],rtol=1e-4,atol=1e-4)
                residual=float(np.linalg.norm(source['independent_mass']@result[reference['qacc_leaf']]-source['independent_smooth'])/max(1.,np.linalg.norm(source['independent_smooth'])))
                if residual>=1e-4:raise AssertionError(('Independent C native wrench force balance',residual))
                item={'case':case['case'],'variant':case['variant'],'passed':True,'kernel_host_tensor_reads':len(reads),
                    'independent_force_balance_relative_residual':residual,'world_wrench_max_error':float(abs(actual-source['world_reference']).max())}
                report['cases'].append(item);write_json(path,report);print('NATIVE_BODY_WRENCH',item,flush=True)
            report.update(state='checked',passed=True,npu_wrench_transport_and_forward_dynamics_verified=True)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            write_json(path,{**report,'checked_at':now()})
            if device is not None:ttnn.close_mesh_device(device)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['reference','export','run']);args=parser.parse_args()
    result={'reference':reference,'export':export,'run':native}[args.mode]()
    raise SystemExit(0 if result.get('state') in {'checked','exported'} else 1)
