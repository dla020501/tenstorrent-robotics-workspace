"""Supervise an independently gated TGS evaluation requested from FastAPI."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from .storage import DATA,ROOT,read_json,write_json,now


def run(identifier,controls,policy_training_run):
    from .decplm_tgs_env import checked_connected
    checked_connected()
    directory=DATA/'decplm/rollouts'/identifier
    launch=read_json(directory/'launch.json',{})
    if launch.get('kind')!='source-tgs-web-launch-v1' or launch.get('id')!=identifier:
        raise ValueError('Require the original TGS web launch record')
    path=directory/'followthrough.json'
    if path.exists():raise FileExistsError('Preserve previous TGS evaluation supervision')
    report=dict(state='starting',pid=os.getpid(),source_run=identifier,steps=[],started_at=now(),
        requested_controls=controls,policy_training_run=policy_training_run,
        full_goal_achieved=False,task_success=False)
    def save():write_json(path,{**report,'updated_at':now()})
    save()
    try:
        for mode in ('run','audit'):
            python=Path(sys.executable) if mode=='run' else ROOT/'.venv-mjx/bin/python'
            command=[str(python),'-m','tt_isaac.decplm_tgs_task',mode,'--id',identifier]
            if mode=='run':command+=['--controls',str(controls),'--policy-training-run',policy_training_run]
            log=directory/('worker.log' if mode=='run' else 'trajectory-audit.log')
            with log.open('w') as stream:
                child=subprocess.Popen(command,cwd=ROOT,env={**os.environ,'TT_VISIBLE_DEVICES':'0',
                    'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},stdout=stream,stderr=stream,start_new_session=True)
            item=dict(name=mode,pid=child.pid,command=command,state='running',log=str(log))
            report['steps'].append(item);report['state']=mode;save()
            while child.poll() is None:time.sleep(2)
            item.update(exit_code=child.returncode,state='finished' if child.returncode==0 else 'failed');save()
            if child.returncode:raise RuntimeError('Original TGS '+mode+' failed; inspect '+str(log))
        result=read_json(directory/'status.json',{});audit=read_json(directory/'trajectory-audit.json',{})
        if not audit.get('passed'):raise ValueError('Original TGS recorded trajectory did not pass independent geometry audit')
        report.update(state='checked',controls=result['controls'],complete_requested_controls=result['controls']==controls,
            task_success=audit.get('task_success',False),lift_retained_to_episode_end=audit.get('lift_retained_to_episode_end',False))
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:save()
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--id',required=True)
    parser.add_argument('--controls',type=int,required=True);parser.add_argument('--policy-training-run',required=True)
    args=parser.parse_args();run(args.id,args.controls,args.policy_training_run)
