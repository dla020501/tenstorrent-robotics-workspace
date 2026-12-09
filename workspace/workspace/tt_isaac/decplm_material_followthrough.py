"""Queue material operators after the existing actual full interval evaluation."""
import os
from pathlib import Path
import subprocess
import sys
import time

from .storage import DATA,ROOT,read_json,write_json,now
from .decplm_parameter_followthrough import alive


def run():
    from .decplm_material_native import checked_reference
    checked_reference()
    upstream=DATA/'decplm/interval-wrenches/evaluation-followthrough.json';predecessor=read_json(upstream,{})
    owner=predecessor.get('pid');identifier=predecessor.get('rollout_id')
    if not owner or not identifier or not alive(owner,'tt_isaac.decplm_wrench_evaluation_followthrough'):
        raise ValueError('Require the actual currently live full interval evaluation controller')
    path=DATA/'decplm/materials/followthrough.json'
    if path.exists():raise FileExistsError('Preserve the previous material queue evidence')
    report={'state':'waiting_for_full_interval_evaluation','pid':os.getpid(),'upstream_pid':owner,'source_run':identifier,
        'task_success':False,'original_domain_randomization_verified':False,'complete_physx_tgs_verified':False,
        'full_goal_achieved':False,'steps':[],'started_at':now(),
        'scope':'Native full-scene material combination and original-source friction-pair operators after the unchanged live task; runtime patch/TGS integration remains separate'}
    def save():write_json(path,{**report,'updated_at':now()})
    def child(label,interpreter,mode):
        log=DATA.parent/'decplm'/f'materials-{label}.log'
        command=[str(interpreter),'-m','tt_isaac.decplm_material_native',mode]
        with log.open('w') as stream:process=subprocess.Popen(command,cwd=ROOT,env={**os.environ,'TT_VISIBLE_DEVICES':'0',
            'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},stdout=stream,stderr=stream,start_new_session=True)
        item={'name':label,'pid':process.pid,'state':'running','command':command,'log':str(log)}
        report['steps'].append(item);report['state']=label;save()
        while process.poll() is None:time.sleep(2)
        item.update(state='finished' if process.returncode==0 else 'failed',exit_code=process.returncode);save()
        if process.returncode:raise RuntimeError(label+' failed; inspect '+str(log))
    save()
    try:
        while alive(owner,'tt_isaac.decplm_wrench_evaluation_followthrough'):
            predecessor=read_json(upstream,{})
            report['verified_live_predecessor']={'pid':owner,'state':predecessor.get('state'),
                'controls':predecessor.get('verified_live_evaluation',{}).get('controls'),'observed_at':now()};save();time.sleep(5)
        predecessor=read_json(upstream,{})
        if not (predecessor.get('state')=='checked' and predecessor.get('evaluation_execution_verified')
                and predecessor.get('interval_event_execution_verified')):
            raise RuntimeError('Existing full interval evaluation and independent audits did not complete')
        checked_reference()
        child('export',ROOT/'.venv-mjx/bin/python','export')
        child('native',Path(sys.executable),'run')
        result=read_json(DATA/'decplm/materials/native.json',{})
        if not (result.get('passed') and result.get('native_material_and_projection_operators_verified')):
            raise RuntimeError('Actual native material operator gates did not pass')
        report.update(state='checked',native_material_operators_verified=True,
            remaining='Full friction-patch preparation/persistence and coupled dual-friction/TGS runtime plus original material-randomized training/evaluation remain unverified')
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:save()
    return report


if __name__=='__main__':run()
