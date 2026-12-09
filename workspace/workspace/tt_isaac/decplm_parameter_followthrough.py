"""Wait for the actual learned evaluation, then validate mutable NPU core stages.

No live task is restarted or preempted. A failed predecessor or numeric gate
stops the sequence, and component success never grants full task/DR credit.
"""
import os
from pathlib import Path
import subprocess
import sys
import time

from .storage import DATA,ROOT,read_json,write_json,now


def alive(pid,module):
    try:return module.encode() in Path(f'/proc/{pid}/cmdline').read_bytes()
    except FileNotFoundError:return False


def run():
    root=DATA/'decplm';upstream=root/'learned-policy-followthrough.json'
    predecessor=read_json(upstream,{});owner=predecessor.get('pid')
    if not owner:raise ValueError('Require the existing actual learned-policy evaluation owner')
    if not predecessor.get('rollout_id'):
        raise ValueError('Start the actual learned-policy rollout before reserving the mutable-model validation queue')
    from .decplm_parameter_native import checked_reference
    checked_reference()
    path=root/'parameterized-core/followthrough.json'
    if path.exists():raise FileExistsError('Preserve existing mutable-core validation evidence')
    report={'state':'waiting_for_learned_evaluation','pid':os.getpid(),'upstream_pid':owner,
        'task_success':False,'full_goal_achieved':False,'original_domain_randomization_verified':False,
        'steps':[],'started_at':now(),
        'scope':'Serial native gates for mutable complete-model articulated core, including four-scene batching; contact/DR runtime integration remains separate'}
    def save():write_json(path,{**report,'updated_at':now()})
    def child(name,interpreter,mode,batch):
        command=[str(interpreter),'-m','tt_isaac.decplm_parameter_native',mode,'--batch-size',str(batch)]
        log=DATA.parent/'decplm'/f'parameter-core-{name}.log'
        with log.open('w') as stream:
            process=subprocess.Popen(command,cwd=ROOT,env={**os.environ,'TT_VISIBLE_DEVICES':'0',
                'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},stdout=stream,stderr=stream,start_new_session=True)
        stage={'name':name,'pid':process.pid,'state':'running','command':command,'log':str(log)}
        report['steps'].append(stage);report['state']=name;save()
        while process.poll() is None:time.sleep(2)
        stage.update(state='finished' if process.returncode==0 else 'failed',exit_code=process.returncode);save()
        if process.returncode:raise RuntimeError(name+' failed; inspect '+str(log))
    save()
    try:
        while alive(owner,'tt_isaac.decplm_learned_policy_followthrough'):
            current=read_json(upstream,{})
            report['verified_live_upstream']={'pid':owner,'state':current.get('state'),
                'observed_at':now(),'rollout_id':current.get('rollout_id'),
                'controls':current.get('verified_live_evaluation',{}).get('controls')}
            save();time.sleep(5)
        final=read_json(upstream,{})
        if not (final.get('state')=='evaluated' and final.get('evaluation_execution_verified')
                and final.get('controls')==750 and final.get('evaluation_audit',{}).get('passed')):
            raise RuntimeError('Actual complete learned-policy evaluation/audit predecessor has not passed')
        report['source_evaluation']=final['rollout_id'];checked_reference()
        for batch in (1,4):
            child(f'export-batch{batch}',ROOT/'.venv-mjx/bin/python','export',batch)
            child(f'native-batch{batch}',Path(sys.executable),'run',batch)
            gate=read_json(root/f'parameterized-core/batch{batch}/native.json',{})
            if not (gate.get('passed') and gate.get('npu_parameter_core_verified') and len(gate.get('cases',[]))==4):
                raise RuntimeError('Mutable-core native evidence did not pass')
        report.update(state='checked',npu_parameter_core_verified=True,
            remaining='Original contact assembly/constraint weighting, bounded drives, randomized DCMotor gains, interval wrenches, reset/event manager and batched full training still need integration')
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:save()
    return report


if __name__=='__main__':run()
