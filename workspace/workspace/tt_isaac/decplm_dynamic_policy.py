"""Actual checkpoint fixtures and guarded live-weight upper-policy inference."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import sys

import numpy as np

from .storage import DATA,ROOT,read_json,write_json,now
from .jax_ppo import parameter_layout,flatten
from .jax_dynamic_policy import function,POLICY


def training_checkpoint(root,identifier):
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',identifier):raise ValueError('Invalid training identifier')
    directory=Path(root)/'training'/identifier
    from .decplm_jobs import read_training
    report=read_training(directory)
    if not (report.get('state')=='finished' and report.get('training_execution_verified')
            and report.get('physics_backend')=='native-ttnn' and report.get('physics_cpu_fallback') is False):
        raise ValueError('Require completed original-runner training with native physical stepping')
    if report.get('learner_backend')=='native-ttnn' and not report.get('native_learner_execution_verified'):
        raise ValueError('Native learned policy requires its independent connected learner audit')
    checkpoint=directory/'runner/model_latest.pt'
    if not checkpoint.is_file():raise ValueError('Learned original policy checkpoint is missing')
    config=read_json(directory/'runner-config.json',{})
    if (config.get('empirical_normalization') is not False
        or config.get('policy',{}).get('activation')!='ELU'
        or config.get('policy',{}).get('bound_scale') is not None):
        raise ValueError('Learned policy normalization or output transform needs a matching adapter')
    return checkpoint,report


def source_hashes():
    return {name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ('jax_dynamic_policy.py','jax_ppo.py')}


def load_parameters(checkpoint):
    import torch
    sys.path.insert(0,str(ROOT/'Decentralized-Pinch-Lift-Move'))
    from decplm_mujoco.policy import load_policy
    model=load_policy(checkpoint).eval()
    layout=parameter_layout([{'name':name,'shape':list(p.shape)} for name,p in model.named_parameters()])
    values={name:p.detach().cpu().numpy().copy() for name,p in model.named_parameters()}
    if not all(np.isfinite(v).all() for v in values.values()):raise ValueError('Nonfinite learned policy parameters')
    vector=flatten(values,layout,'')
    return model,layout,vector


def fixtures(training_identifier='runner-native-reset-02'):
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0,str(ROOT/'Decentralized-Pinch-Lift-Move'))
    from decplm_mujoco.paths import HIGH_CHECKPOINT
    root=DATA/'decplm';directory=root/'dynamic-policy';directory.mkdir(exist_ok=True)
    learned,training=training_checkpoint(root,training_identifier)
    if training.get('learner_backend')=='native-ttnn':
        source=root/'training'/training_identifier/'native-learner-updates/update-0001.npz';key='input.5'
    else:
        source=root/'learner-fixtures/native-observation-ppo-01/learner-capture/update-0001.npz';key='observations'
    with np.load(source) as a:observations=a[key][:2].copy()
    report={'state':'preparing','passed':False,'policy':POLICY,'task_success':False,'cases':[],
            'scope':'The original actor on actual recorded observations with published and learned checkpoint weights; diagnostic final-bias change only tests live binding',
            'source_sha256':source_hashes(),'observations_source_sha256':hashlib.sha256(source.read_bytes()).hexdigest()}
    try:
        for number,checkpoint in enumerate((HIGH_CHECKPOINT,learned,HIGH_CHECKPOINT)):
            model,layout,vector=load_parameters(checkpoint)
            if number==2:
                with torch.no_grad():model.actor[4].bias.add_(.25)
                vector=flatten({name:p.detach().numpy().copy() for name,p in model.named_parameters()},layout,'')
            with torch.no_grad():expected=model.actor(torch.from_numpy(observations)).numpy().copy()
            np.savez(directory/f'case-{number}.npz',observations=observations,parameters=vector,reference=expected)
            report['cases'].append({'case':number,'checkpoint':str(checkpoint),
                                    'checkpoint_sha256':hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
                                    'fixture_sha256':hashlib.sha256((directory/f'case-{number}.npz').read_bytes()).hexdigest(),
                                    'diagnostic_bias_change':number==2})
        report.update(state='prepared',layout=layout,training_source=training['id'])
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(directory/'fixtures.json',{**report,'checked_at':now()})
    return report


def reference():
    os.environ['JAX_PLATFORMS']='cpu'
    import jax
    directory=DATA/'decplm/dynamic-policy';fixtures=read_json(directory/'fixtures.json',{})
    if fixtures.get('state')!='prepared' or fixtures.get('source_sha256')!=source_hashes():
        raise ValueError('Prepare current actual checkpoint fixtures first')
    infer=jax.jit(function(fixtures['layout']),backend='cpu')
    report={'state':'checking','passed':False,'task_success':False,'policy':POLICY,
            'source_sha256':source_hashes(),'fixtures_sha256':hashlib.sha256((directory/'fixtures.json').read_bytes()).hexdigest(),'cases':[]}
    for record in fixtures['cases']:
        path=directory/f'case-{record["case"]}.npz'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=record['fixture_sha256']:raise ValueError('Policy fixture changed')
        with np.load(path) as a:
            actual=np.asarray(infer(a['observations'],a['parameters'])[0]);expected=a['reference']
        row={'case':record['case'],'max_error':float(np.max(abs(actual-expected))),
             'passed':bool(np.allclose(actual,expected,atol=1e-4,rtol=1e-4))}
        report['cases'].append(row);print('LIVE_POLICY_CPU',row,flush=True)
    report.update(state='checked',passed=all(c['passed'] for c in report['cases']),checked_at=now())
    write_json(directory/'reference.json',report)
    return report


def gate(directory):
    reference=read_json(directory/'reference.json',{})
    if not reference.get('passed') or reference.get('source_sha256')!=source_hashes():
        raise ValueError('Live-weight original upper policy needs current independent reference checks')
    fixtures=read_json(directory/'fixtures.json',{})
    if reference['fixtures_sha256']!=hashlib.sha256((directory/'fixtures.json').read_bytes()).hexdigest():
        raise ValueError('Live-weight policy fixtures changed after validation')
    return fixtures,reference


def export():
    import fcntl,site
    from .storage import device_lock_path
    directory=DATA/'decplm/dynamic-policy';fixtures,reference=gate(directory)
    temporary=directory/f'tmp-{os.getpid()}';temporary.mkdir(exist_ok=True)
    os.environ.update(TT_VISIBLE_DEVICES='0',JAX_PLATFORMS='tt,cpu',TMPDIR=str(temporary))
    site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        import jax
        from tt_jax import codegen_py
        from .jax_linalg import install_tt_lowerings
        jax.devices('cpu');install_tt_lowerings()
        with np.load(directory/'case-0.npz') as a:inputs=[a[k].copy() for k in ('observations','parameters')]
        codegen_py(function(fixtures['layout']),*[jax.device_put(v,jax.devices('tt')[0]) for v in inputs],
                   compiler_options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'},
                   export_path=str(directory/'codegen'))
        graph=directory/'codegen/graph_0/main.py'
        write_json(directory/'contract.json',{'state':'exported','policy':POLICY,'layout':fixtures['layout'],
            'source_sha256':source_hashes(),'reference_sha256':hashlib.sha256((directory/'reference.json').read_bytes()).hexdigest(),
            'graph_sha256':hashlib.sha256(graph.read_bytes()).hexdigest(),'task_success':False,'checked_at':now()})


def native():
    import fcntl
    from .storage import device_lock_path
    os.environ['TT_VISIBLE_DEVICES']='0'
    directory=DATA/'decplm/dynamic-policy';fixtures,reference=gate(directory)
    contract=read_json(directory/'contract.json',{})
    graph=directory/'codegen/graph_0'
    if (contract.get('graph_sha256')!=hashlib.sha256((graph/'main.py').read_bytes()).hexdigest()
        or contract.get('state')!='exported' or contract.get('policy')!=POLICY
        or contract.get('source_sha256')!=source_hashes()
        or contract.get('reference_sha256')!=hashlib.sha256((directory/'reference.json').read_bytes()).hexdigest()):
        raise ValueError('Dynamic policy exported graph changed')
    import torch,ttnn
    from .decplm_world import Program
    from .generated_runtime import device_only
    sys.path.insert(0,str(graph));import utils
    torch.set_num_threads(1);device=None
    report={'state':'checking','passed':False,'task_success':False,'policy':POLICY,'cases':[],
            'source_sha256':source_hashes(),'graph_sha256':contract['graph_sha256'],
            'scope':'Original dynamic-weight actor inference only; no physical trajectory or learned-policy task success'}
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            program=Program(graph,utils);outputs=[]
            for record in fixtures['cases']:
                path=directory/f'case-{record["case"]}.npz'
                if hashlib.sha256(path.read_bytes()).hexdigest()!=record['fixture_sha256']:raise ValueError('Policy fixture changed')
                with np.load(path) as a:
                    inputs=[ttnn.from_torch(torch.from_numpy(a[k].copy()),dtype=ttnn.float32,
                            layout=ttnn.ROW_MAJOR_LAYOUT,device=device) for k in ('observations','parameters')]
                    expected=a['reference'].copy()
                with device_only(utils) as reads:result=program(inputs)[0]
                actual=ttnn.to_torch(result).numpy().copy();outputs.append(actual)
                on_device=ttnn.is_tensor_storage_on_device(result)
                report['cases'].append({'case':record['case'],'max_error':float(np.max(abs(actual-expected))),
                    'on_device':on_device,
                    'passed':bool(np.allclose(actual,expected,rtol=1e-4,atol=1e-4)) and not reads and on_device})
            report['live_weight_delta_error']=float(np.max(abs((outputs[2]-outputs[0])-.25)))
            report.update(state='checked',passed=all(r['passed'] for r in report['cases']) and report['live_weight_delta_error']<1e-4)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            write_json(directory/'native.json',{**report,'checked_at':now()})
            if device is not None:ttnn.close_mesh_device(device)
    return report


def validated_contract(root):
    directory=Path(root)/'dynamic-policy';gate(directory)
    contract=read_json(directory/'contract.json',{});native=read_json(directory/'native.json',{})
    graph=directory/'codegen/graph_0/main.py'
    if not (native.get('passed') and native.get('policy')==POLICY and native.get('source_sha256')==source_hashes()
            and contract.get('source_sha256')==source_hashes() and contract.get('policy')==POLICY
            and native.get('graph_sha256')==contract.get('graph_sha256')
            and graph.is_file() and hashlib.sha256(graph.read_bytes()).hexdigest()==native['graph_sha256']):
        raise ValueError('Live-weight original upper policy needs current actual NPU inference validation')
    return directory,contract


def resolve_policy(root,identifier):
    root=Path(root);directory,contract=validated_contract(root)
    checkpoint,training=training_checkpoint(root,identifier)
    model,layout,parameters=load_parameters(checkpoint)
    if layout!=contract['layout']:raise ValueError('Learned original actor parameter ordering changed')
    descriptor={'kind':POLICY,'training_run':identifier,
                'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                'parameters_sha256':hashlib.sha256(parameters.tobytes()).hexdigest(),
                'graph_sha256':contract['graph_sha256'],
                'adapter_sha256':hashlib.sha256(Path(__file__).with_name('decplm_learned_env.py').read_bytes()).hexdigest()}
    return descriptor,model,parameters,training


def policy_descriptor(root,identifier):
    return resolve_policy(root,identifier)[0]


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['fixtures','reference','export','run'])
    parser.add_argument('--training-run',default='runner-native-reset-02')
    args=parser.parse_args()
    if args.mode=='fixtures':fixtures(args.training_run)
    elif args.mode=='export':export()
    else:
        result=reference() if args.mode=='reference' else native();raise SystemExit(0 if result['passed'] else 1)
