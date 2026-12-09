"""Independent post-run CPU audit of actual connected native PPO updates."""
import argparse
import hashlib
import os
from pathlib import Path

import numpy as np

from .storage import ROOT,read_json,write_json,now
from .jax_ppo import functions,POLICY
from .decplm_ppo import compare


def verify_checkpoint(directory,layout,final_state):
    """The policy selected for evaluation must be the actual NPU result."""
    try:import torch
    except ModuleNotFoundError:
        # The independent JAX environment intentionally has no Torch install.
        # Use the runtime's reader for deserialization only; all audit math
        # above remains on the explicitly selected independent JAX CPU backend.
        import site,sys
        site.addsitedir(str(ROOT/f'.venv/lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages'))
        import torch
    path=Path(directory)/'runner/model_latest.pt'
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    optimizer=checkpoint['optimizer_state_dict']
    groups=optimizer['param_groups']
    if len(groups)!=1 or len(groups[0]['params'])!=len(layout):
        raise ValueError('Saved native learner optimizer parameter layout changed')
    arrays=[[],[],[]];counts=[]
    for record,identifier in zip(layout,groups[0]['params']):
        parameter=checkpoint['model_state_dict'][record['name']]
        state=optimizer['state'][identifier]
        for target,value in zip(arrays,(parameter,state['exp_avg'],state['exp_avg_sq'])):
            value=value.detach().cpu().numpy()
            if list(value.shape)!=record['shape']:
                raise ValueError('Saved native learner parameter/moment shape changed')
            target.append(value.reshape(-1))
        counts.append(float(state['step']))
    if len(set(counts))!=1:
        raise ValueError('Saved native learner Adam counters disagree')
    values=[*[np.concatenate(parts) for parts in arrays],np.asarray(counts[0],dtype='float32')]
    if any(not np.array_equal(value,expected) for value,expected in zip(values,final_state[:4])):
        raise ValueError('Saved checkpoint differs from the final actual native parameters or Adam state')
    return {'passed':True,'parameters_and_adam_state_exact':True,
            'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'file':str(path)}


def run(directory):
    os.environ['JAX_PLATFORMS']='cpu'
    directory=Path(directory);training=read_json(directory/'status.json',{})
    records=read_json(directory/'native-learner-updates/capture.json',{})
    runtime=training.get('native_learner_runtime',{})
    if not (training.get('state')=='finished' and training.get('training_execution_verified')
            and training.get('learner_backend')=='native-ttnn' and training.get('physics_backend')=='native-ttnn'
            and training.get('physics_cpu_fallback') is False and records.get('state')=='recorded'
            and records.get('source_run')==training.get('id') and records.get('policy')==POLICY
            and runtime.get('learner_cpu_fallback') is False and runtime.get('kernel_host_tensor_reads')==0
            and records.get('graphs_sha256')==runtime.get('graphs_sha256')
            and runtime.get('torch_autograd_blocked_during_update') is True
            and runtime.get('unchanged_physics_state_audits')==training.get('iterations_requested')):
        raise ValueError('Require stopped connected native-physics/native-learner training with audited tensor guards')
    expected_updates=training['iterations_requested']*20
    if len(records['cases'])!=expected_updates or runtime.get('updates')!=expected_updates:
        raise ValueError('Missing actual native learner updates')
    import jax
    program=jax.jit(functions(records['layout'],records['config'])['update'],backend='cpu')
    report={'state':'checking','passed':False,'task_success':False,'source_run':training['id'],
            'native_learner_execution_verified':False,'policy':POLICY,'cases':[],
            'scope':'Independent post-run JAX CPU gradients/Adam vs every actual connected native update, with parameter/moment continuity; CPU rollout sampling/storage/GAE remain explicit',
            'capture_sha256':hashlib.sha256((directory/'native-learner-updates/capture.json').read_bytes()).hexdigest()}
    path=directory/'native-learner-audit.json';previous=None
    try:
        for number,record in enumerate(records['cases'],1):
            file=directory/'native-learner-updates'/record['file']
            if record['update']!=number or hashlib.sha256(file.read_bytes()).hexdigest()!=record['sha256']:
                raise ValueError('Native update recording sequence or content changed')
            with np.load(file,allow_pickle=False) as a:
                inputs=[a[f'input.{i}'].copy() for i in range(14)]
                actual=[a[f'output.{i}'].copy() for i in range(6)]
            continuous=previous is None or all(np.array_equal(v,expected) for v,expected in zip(inputs[:4],previous[:4]))
            if not continuous:raise ValueError('Native parameters or Adam moments were replaced between updates')
            expected=[np.asarray(x) for x in program(*inputs)]
            fields=compare(actual,expected)
            metric_error=float(np.linalg.norm(actual[5]-expected[5])/max(1.,np.linalg.norm(expected[5])))
            item={'update':number,'comparisons':fields,'metric_relative_error':metric_error,
                  'state_continuous':continuous,'passed':all(x['passed'] for x in fields) and metric_error<1e-4}
            report['cases'].append(item);write_json(path,report);previous=actual
        report['checkpoint_mirror']=verify_checkpoint(directory,records['layout'],previous)
        report.update(state='checked',passed=all(x['passed'] for x in report['cases']))
        report['native_learner_execution_verified']=report['passed']
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--training',type=Path,required=True)
    args=parser.parse_args();result=run(args.training.resolve())
    raise SystemExit(0 if result['passed'] else 1)
