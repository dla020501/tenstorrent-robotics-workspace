"""CPU/TT gates for the original task's recorded PPO gradient/Adam updates."""
import argparse
import hashlib
import os
from pathlib import Path

import numpy as np

from .storage import read_json,write_json,now
from .jax_ppo import BATCH_FIELDS,functions,parameter_layout,flatten,POLICY


def load_case(directory,record,layout):
    path=directory/record['file']
    if hashlib.sha256(path.read_bytes()).hexdigest()!=record['sha256']:
        raise ValueError('Recorded original PPO fixture changed')
    with np.load(path,allow_pickle=False) as archive:
        values={k:archive[k].copy() for k in archive.files}
    steps=[float(values['step.'+r['name']]) for r in layout]
    if len(set(steps))!=1:raise ValueError('Original Adam parameter step counters differ')
    inputs=[flatten(values,layout,prefix) for prefix in ('parameter.','exp_avg.','exp_avg_sq.')]
    inputs += [np.asarray(steps[0],dtype='float32'),values['learning_rate']]
    inputs += [values[name] for name in BATCH_FIELDS]
    expected=[flatten(values,layout,prefix) for prefix in
              ('updated_parameter.','updated_exp_avg.','updated_exp_avg_sq.')]
    expected += [np.asarray(steps[0]+1,dtype='float32'),flatten(values,layout,'clipped_gradient.')]
    return inputs,expected


def compare(actual,expected):
    cases=[]
    for name,a,e in zip(('parameters','first_moment','second_moment','step','clipped_gradient'),actual,expected):
        a=np.asarray(a,dtype='float64');e=np.asarray(e,dtype='float64')
        absolute=float(np.max(abs(a-e)))
        relative=float(np.linalg.norm(a-e)/max(np.linalg.norm(e),1e-7))
        cases.append({'field':name,'max_absolute_error':absolute,'relative_norm_error':relative,
                      'passed':bool(np.isfinite(a).all()) and absolute<1e-4 and relative<1e-4})
    return cases


def reference(directory):
    os.environ['JAX_PLATFORMS']='cpu'
    import jax
    capture=read_json(directory/'capture.json',{})
    if capture.get('state')!='recorded' or not capture.get('cases'):
        raise ValueError('Require completed original PPO update captures')
    layout=parameter_layout(capture['parameters']);program=jax.jit(functions(layout,capture)['update'],backend='cpu')
    training=read_json(directory.parent/'status.json',{})
    native_source=(training.get('physics_backend')=='native-ttnn'
                   and training.get('physics_cpu_fallback') is False
                   and training.get('training_execution_verified') is True
                   and training.get('id')==capture['source_run'])
    report={'state':'checking','passed':False,'task_success':False,'policy':POLICY,
            'source_is_native_training':native_source,'source_run':capture['source_run'],
            'capture_sha256':hashlib.sha256((directory/'capture.json').read_bytes()).hexdigest(),
            'source_sha256':{name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                            for name in ('jax_ppo.py','decplm_learner_capture.py')},
            'scope':'Independent JAX loss/backpropagation/clipping/Adam vs actual original Torch PPO updates; no NPU training execution claim',
            'layout':layout,'cases':[]}
    path=directory/'reference.json';write_json(path,report)
    try:
        for record in capture['cases']:
            inputs,expected=load_case(directory,record,layout)
            actual=[np.asarray(x) for x in program(*inputs)]
            fields=compare(actual,expected)
            row={'update':record['update'],'passed':all(f['passed'] for f in fields),
                 'comparisons':fields,'loss_metrics':actual[-1].tolist()}
            report['cases'].append(row)
            np.savez(directory/f'update-{record["update"]:04d}-cpu.npz',
                     **{str(i):x for i,x in enumerate(actual)})
            write_json(path,report);print('PPO_CPU',row,flush=True)
        report.update(state='checked',passed=all(r['passed'] for r in report['cases']))
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    return report


def checked_source(directory):
    capture=read_json(directory/'capture.json',{})
    reference=read_json(directory/'reference.json',{})
    if not (reference.get('passed') and reference.get('source_is_native_training')):
        raise ValueError('Native learner export requires actual original training on native NPU physics, not offline observation fixtures')
    if hashlib.sha256((directory/'capture.json').read_bytes()).hexdigest()!=reference['capture_sha256']:
        raise ValueError('Original PPO capture changed after CPU validation')
    for name,digest in reference['source_sha256'].items():
        if hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()!=digest:
            raise ValueError('PPO source needs CPU revalidation: '+name)
    return capture,reference


def export(directory):
    import fcntl,site
    from .storage import device_lock_path
    capture,reference=checked_source(directory)
    temporary=directory/f'tmp-{os.getpid()}';temporary.mkdir(exist_ok=True)
    os.environ.update(TT_VISIBLE_DEVICES='0',JAX_PLATFORMS='tt,cpu',TMPDIR=str(temporary))
    site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        import jax
        from tt_jax import codegen_py
        from .jax_linalg import install_tt_lowerings
        jax.devices('cpu');install_tt_lowerings()
        inputs,_=load_case(directory,capture['cases'][0],reference['layout'])
        contract={'state':'exporting','policy':POLICY,'source_run':capture['source_run'],
                  'reference_sha256':hashlib.sha256((directory/'reference.json').read_bytes()).hexdigest(),
                  'inputs':[{'shape':list(x.shape),'dtype':str(x.dtype)} for x in inputs],
                  'output_fields':['parameters','first_moment','second_moment','step','clipped_gradient','metrics'],
                  'task_success':False}
        write_json(directory/'contract.json',contract)
        try:
            programs=functions(reference['layout'],capture)
            with np.load(directory/capture['cases'][0]['file']) as case:
                clipped=flatten(case,reference['layout'],'clipped_gradient.')
            examples={'update':inputs,'gradient':[inputs[0],*inputs[5:]],'adam':[*inputs[:5],clipped]}
            contract['programs']=list(programs);contract['graphs_sha256']={}
            contract['program_inputs']={name:[{'shape':list(x.shape),'dtype':str(x.dtype)} for x in values]
                                        for name,values in examples.items()}
            for name,program in programs.items():
                print('EXPORT_PPO',name,flush=True)
                codegen_py(program,*[jax.device_put(x,jax.devices('tt')[0]) for x in examples[name]],
                    compiler_options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'},
                    export_path=str(directory/name/'codegen'))
                graph=directory/name/'codegen/graph_0/main.py'
                contract['graphs_sha256'][name]=hashlib.sha256(graph.read_bytes()).hexdigest()
                write_json(directory/'contract.json',contract)
            contract.update(state='exported')
        except BaseException as error:
            contract.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:write_json(directory/'contract.json',{**contract,'updated_at':now()})


def native(directory):
    import fcntl,sys,time
    from .storage import device_lock_path
    os.environ['TT_VISIBLE_DEVICES']='0'
    capture,reference=checked_source(directory)
    contract=read_json(directory/'contract.json',{})
    if not (contract.get('state')=='exported' and contract.get('policy')==POLICY
            and contract.get('reference_sha256')==hashlib.sha256((directory/'reference.json').read_bytes()).hexdigest()
            and set(contract.get('programs',[]))=={'update','gradient','adam'}):
        raise ValueError('Original PPO native/export contract changed')
    for name in contract['programs']:
        graph=directory/name/'codegen/graph_0/main.py'
        if contract['graphs_sha256'].get(name)!=hashlib.sha256(graph.read_bytes()).hexdigest():
            raise ValueError('Original PPO native/export graph changed: '+name)
    import torch,ttnn
    from .decplm_world import Program
    from .generated_runtime import device_only,RUNTIME_AUDIT_VERSION
    sys.path.insert(0,str(directory/'update/codegen/graph_0'));import utils
    torch.set_num_threads(1);device=None;started=time.perf_counter()
    report={'state':'checking','passed':False,'task_success':False,'policy':POLICY,
            'source_run':capture['source_run'],'source_is_native_training':True,
            'learner_backend':'native-ttnn','learner_cpu_fallback':False,
            'scope':'Native dynamic actor/critic PPO loss, backpropagation, clipping and Adam on actual original-training mini-batches; not a connected NPU learner or full randomized training outcome yet',
            'runtime_audit_version':RUNTIME_AUDIT_VERSION,'graphs_sha256':contract['graphs_sha256'],'cases':[]}
    path=directory/'native.json';write_json(path,report)
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            programs={name:Program(directory/name/'codegen/graph_0',utils) for name in contract['programs']}
            for record in capture['cases']:
                inputs,expected=load_case(directory,record,reference['layout'])
                uploaded=[ttnn.from_torch(torch.from_numpy(np.asarray(x).copy()),dtype=ttnn.float32,
                          layout=ttnn.ROW_MAJOR_LAYOUT,device=device) for x in inputs]
                with device_only(utils) as reads:
                    outputs=programs['update'](uploaded)
                    gradient,gradient_metrics=programs['gradient']([uploaded[0],*uploaded[5:]])
                    split=programs['adam']([*uploaded[:5],gradient])
                actual=[ttnn.to_torch(x).numpy().copy() for x in outputs]
                fields=compare(actual,expected)
                split_values=[ttnn.to_torch(x).numpy().copy() for x in [*split,gradient,gradient_metrics]]
                split_fields=compare(split_values,expected)
                with np.load(directory/f'update-{record["update"]:04d}-cpu.npz') as oracle:
                    metrics=np.asarray(oracle['5'],dtype='float64')
                metric_error=float(np.max(abs(actual[5]-metrics)))
                metric_relative=float(np.linalg.norm(actual[5]-metrics)/max(1.,np.linalg.norm(metrics)))
                split_metric_relative=float(np.linalg.norm(split_values[5]-metrics)/max(1.,np.linalg.norm(metrics)))
                row={'update':record['update'],'comparisons':fields,'split_comparisons':split_fields,
                     'loss_metrics':actual[5].tolist(),
                     'metric_absolute_error':metric_error,'metric_relative_error':metric_relative,
                     'kernel_host_tensor_reads':len(reads),
                     'passed':all(f['passed'] for f in fields+split_fields) and metric_relative<1e-4
                              and split_metric_relative<1e-4 and not reads}
                report['cases'].append(row);write_json(path,report);print('PPO_NATIVE',row,flush=True)
                np.savez(directory/f'update-{record["update"]:04d}-native.npz',
                         **{str(i):x for i,x in enumerate(actual)})
                if not row['passed']:raise AssertionError('Native original PPO update differs: '+str(row))
            report.update(state='checked',passed=True,split_update_passed=True)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            write_json(path,{**report,'checked_at':now(),'wall_seconds':time.perf_counter()-started})
            if device is not None:ttnn.close_mesh_device(device)
    return report


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['reference','export','run'])
    parser.add_argument('--capture',type=Path,required=True)
    args=parser.parse_args()
    if args.mode=='export':export(args.capture.resolve());return
    result=reference(args.capture.resolve()) if args.mode=='reference' else native(args.capture.resolve())
    raise SystemExit(0 if result['passed'] else 1)


if __name__=='__main__':main()
