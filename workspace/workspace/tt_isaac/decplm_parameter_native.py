"""Export/validate mutable complete-scene core stages on one Tenstorrent chip.

Independent numeric gates only: no task integration or randomized-training
credit. Native state outputs feed subsequent stages without host replacements.
"""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import site
import sys

import numpy as np

from .storage import DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_core import FIELDS,STAGES,POLICY,source_hashes


def checked_reference():
    root=DATA/'decplm';directory=root/'parameterized-core'
    reference=read_json(directory/'reference.json',{})
    if not (reference.get('passed') and reference.get('policy')==POLICY
            and reference.get('source_sha256')==source_hashes()
            and len(reference.get('cases',[]))==8
            and [s['name'] for s in reference.get('stages',[])]==list(STAGES)
            and reference.get('model_sha256')==hashlib.sha256((root/'scene-mjx.mjb').read_bytes()).hexdigest()
            and reference.get('fixtures_sha256')):
        raise ValueError('Mutable complete-scene core needs current independent serial/batched CPU validation')
    for name,digest in reference['fixtures_sha256'].items():
        if Path(name).name!=name or hashlib.sha256((directory/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Validated mutable-core fixture changed: '+name)
    return root,directory,reference


def export(batch_size):
    root,directory,reference=checked_reference()
    target=directory/f'batch{batch_size}';target.mkdir(exist_ok=True)
    temporary=target/f'tmp-{os.getpid()}';temporary.mkdir(exist_ok=True)
    os.environ.update(TT_VISIBLE_DEVICES='0',JAX_PLATFORMS='tt,cpu',TMPDIR=str(temporary))
    site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
    contract={'state':'exporting','policy':POLICY,'batch_size':batch_size,'task_success':False,
        'reference_sha256':hashlib.sha256((directory/'reference.json').read_bytes()).hexdigest(),
        'native_adapter_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'stages':[]}
    path=target/'contract.json';write_json(path,contract)
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import jax
            import mujoco
            from mujoco import mjx
            from mujoco.mjx._src import smooth,forward
            from tt_jax import codegen_py
            from .jax_linalg import install_tt_lowerings
            from .jax_mjx_compat import install
            from .mjx_parameter_partition import ParameterizedStage
            cpu=jax.devices('cpu')[0];install_tt_lowerings();install()
            model_c=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'))
            with jax.default_device(cpu):model=mjx.put_model(model_c);template=mjx.make_data(model_c)
            for expected in reference['stages']:
                name=expected['name'];fn=getattr(smooth,name,None) or getattr(forward,name)
                stage=ParameterizedStage(name,model,template,fn,FIELDS)
                # TT-compatible zero-spring/transmission rewrites can eliminate
                # an unused Data input. Preserve semantic field mapping and
                # validate the rewritten program on every original CPU fixture;
                # never silently admit an added input or changed output layout.
                if any(item not in expected['inputs'] for item in stage.info['inputs']):
                    raise ValueError('Mutable stage requires an unvalidated input: '+name)
                selection=[expected['inputs'].index(item) for item in stage.info['inputs']]
                if stage.info['input_shapes']!=[expected['input_shapes'][i] for i in selection]:
                    raise ValueError('Mutable stage input shape drift: '+name)
                for key in ('output_leaves','output_shapes'):
                    if stage.info[key]!=expected[key]:raise ValueError('Mutable stage layout drift: '+name+' '+key)
                records=[]
                cpu_program=jax.jit(stage.function,backend='cpu');rewrite_errors=[]
                for case in range(4):
                    with np.load(directory/f'{name}-inputs-{case}.npz') as a:
                        values=[a[str(i)].copy() for i in selection]
                        records.append(values)
                    actual=cpu_program(*values)
                    with np.load(directory/f'{name}-reference-{case}.npz') as oracle:
                        errors=[]
                        for index,value in zip(stage.outputs,actual):
                            value=np.asarray(value);np.testing.assert_allclose(value,oracle[str(index)],rtol=1e-4,atol=1e-4,err_msg=name+' compatible CPU rewrite')
                            errors.append(float(np.max(abs(value-oracle[str(index)]))))
                        rewrite_errors.append(max(errors,default=0.))
                inputs=records[0] if batch_size==1 else [np.stack(values) for values in zip(*records)]
                function=stage.function if batch_size==1 else jax.vmap(stage.function)
                print('EXPORT_PARAMETER_CORE',name,'batch',batch_size,flush=True)
                codegen_py(function,*[jax.device_put(v,jax.devices('tt')[0]) for v in inputs],
                    compiler_options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'},
                    export_path=str(target/name/'codegen'))
                graph=target/name/'codegen/graph_0/main.py'
                contract['stages'].append({**stage.info,'source_input_selection':selection,
                    'compatible_rewrite_cpu_max_errors':rewrite_errors,
                    'graph_sha256':hashlib.sha256(graph.read_bytes()).hexdigest()})
                write_json(path,contract)
            contract['state']='exported'
        except BaseException as error:
            contract.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:write_json(path,{**contract,'updated_at':now()})
    return contract


def native(batch_size):
    os.environ['TT_VISIBLE_DEVICES']='0'
    root,directory,reference=checked_reference();target=directory/f'batch{batch_size}'
    contract=read_json(target/'contract.json',{})
    if not (contract.get('state')=='exported' and contract.get('batch_size')==batch_size
            and len(contract.get('stages',[]))==len(STAGES)
            and contract.get('reference_sha256')==hashlib.sha256((directory/'reference.json').read_bytes()).hexdigest()
            and contract.get('native_adapter_sha256')==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()):
        raise ValueError('Mutable-core native export contract is stale')
    import torch,ttnn
    from .decplm_world import Program
    from .generated_runtime import device_only,RUNTIME_AUDIT_VERSION
    sys.path.insert(0,str(target/STAGES[0]/'codegen/graph_0'));import utils
    torch.set_num_threads(1)
    report={'state':'checking','passed':False,'policy':POLICY,'batch_size':batch_size,'task_success':False,
        'npu_parameter_core_verified':False,'original_domain_randomization_verified':False,
        'physics_cpu_fallback':False,'runtime_audit_version':RUNTIME_AUDIT_VERSION,'stages':[],'cases':[],
        'reference_sha256':contract['reference_sha256'],'model_sha256':reference['model_sha256'],
        'scope':'Native complete-model core with tensor mass/inertia/arm gains, serial or four-scene batch; CPU results are independent comparisons, never intermediate replacements. Contacts and original randomized training remain unintegrated'}
    path=target/'native.json';write_json(path,report);device=None
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            def upload(value):
                return ttnn.from_torch(torch.from_numpy(np.asarray(value).copy()),dtype=ttnn.float32,
                                      layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            names=read_json(root/'runtime/schema.json')['names']
            inverse={v:k for k,v in names.items()}
            # A batch-1 graph checks all four property settings, not just nominal.
            for cases in ([list(range(4))] if batch_size==4 else [[i] for i in range(4)]):
                state={};initial=[];parameters=[]
                for case in cases:
                    with np.load(directory/f'initial-state-{case}.npz') as a:initial.append({k:a[k].copy() for k in a.files})
                    with np.load(directory/f'parameters-{case}.npz') as a:parameters.append({k:a[k].copy() for k in a.files})
                def tensor(values):return upload(values[0] if batch_size==1 else np.stack(values))
                model_inputs={field:tensor([p[field] for p in parameters]) for field in FIELDS}
                produced=set()
                for info in contract['stages']:
                    name=info['name'];graph=target/name/'codegen/graph_0'
                    if hashlib.sha256((graph/'main.py').read_bytes()).hexdigest()!=info['graph_sha256']:
                        raise ValueError('Mutable-core native graph changed: '+name)
                    program=Program(graph,utils);arguments=[]
                    for item in info['inputs']:
                        if 'parameter' in item:arguments.append(model_inputs[item['parameter']]);continue
                        index=item['data_leaf']
                        if index not in state:
                            if index in produced:raise ValueError('A native intermediate was lost; CPU replacement forbidden')
                            state[index]=tensor([a[str(index)] for a in initial])
                        arguments.append(state[index])
                    with device_only(utils) as reads:outputs=program(arguments)
                    if reads:raise AssertionError('Mutable-core native math read a CPU control value')
                    actuals={i:ttnn.to_torch(value).numpy().copy() for i,value in zip(info['output_leaves'],outputs)}
                    max_errors={}
                    for index,value in actuals.items():
                        expected=[]
                        for case in cases:
                            with np.load(directory/f'{name}-reference-{case}.npz') as a:expected.append(a[str(index)].copy())
                        expected=expected[0] if batch_size==1 else np.stack(expected)
                        max_errors[inverse.get(index,str(index))]=float(np.max(abs(value-expected)))
                        if index!=names['qacc_smooth']:
                            np.testing.assert_allclose(value,expected,rtol=1e-4,atol=1e-4,err_msg=name)
                    state.update(zip(info['output_leaves'],outputs));produced.update(info['output_leaves'])
                    report['stages'].append({'name':name,'cases':cases,'passed':True,'max_errors':max_errors,
                        'kernel_host_tensor_reads':len(reads),'mutable_model_fields':[i['parameter'] for i in info['inputs'] if 'parameter' in i]})
                    write_json(path,report);print('NATIVE_PARAMETER_CORE',name,cases,max_errors,flush=True)
                final={name:ttnn.to_torch(state[names[name]]).numpy().copy() for name in
                       ('qM','qfrc_smooth','qfrc_bias','qfrc_actuator','qacc_smooth')}
                for row,case in enumerate(cases):
                    values={key:(value if batch_size==1 else value[row]) for key,value in final.items()}
                    with np.load(directory/f'independent-{case}.npz') as oracle:
                        for name,key in [('qM','mass'),('qfrc_smooth','smooth'),('qfrc_bias','bias'),('qfrc_actuator','actuator')]:
                            np.testing.assert_allclose(values[name],oracle[key],rtol=1e-4,atol=1e-4,err_msg=name+' independent C')
                        balance=float(np.linalg.norm(oracle['mass']@values['qacc_smooth']-oracle['smooth'])/
                                      max(1.,np.linalg.norm(oracle['smooth'])))
                    if not np.isfinite(balance) or balance>=1e-4:raise AssertionError(('Independent C native force balance',case,balance))
                    report['cases'].append({'case':case,'passed':True,'independent_force_balance_relative_residual':balance})
                    np.savez(target/f'actual-{case}.npz',**values)
            report.update(state='checked',passed=True,npu_parameter_core_verified=True)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            write_json(path,{**report,'checked_at':now()})
            if device is not None:ttnn.close_mesh_device(device)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['export','run'])
    parser.add_argument('--batch-size',type=int,choices=[1,4],default=1);args=parser.parse_args()
    result=export(args.batch_size) if args.mode=='export' else native(args.batch_size)
    raise SystemExit(0 if result.get('state') in {'exported','checked'} else 1)
