"""Run the complete original adaptive task only after continuous TGS proof."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from .storage import DATA,ROOT,read_json,write_json,now


def run(identifier):
    from .decplm_tgs_env import checked_connected
    checked_connected()
    path=DATA/'decplm/tgs-island/task-followthrough.json'
    if path.exists():raise FileExistsError('Preserve previous original TGS task execution')
    report=dict(state='starting',pid=os.getpid(),run_id=identifier,steps=[],started_at=now(),
        task_success=False,full_goal_achieved=False,complete_physx_tgs_verified=False)
    def save():write_json(path,{**report,'updated_at':now()})
    save()
    try:
        for mode in ('run','audit'):
            python=Path(sys.executable) if mode=='run' else ROOT/'.venv-mjx/bin/python'
            directory=DATA/'decplm/rollouts'/identifier;directory.mkdir(exist_ok=True)
            log=directory/('worker.log' if mode=='run' else 'trajectory-audit.log')
            command=[str(python),'-m','tt_isaac.decplm_tgs_task',mode,'--id',identifier]
            with log.open('w') as stream:
                child=subprocess.Popen(command,cwd=ROOT,env={**os.environ,'TT_VISIBLE_DEVICES':'0',
                    'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},stdout=stream,stderr=stream,start_new_session=True)
            item=dict(name=mode,pid=child.pid,state='running',log=str(log),command=command)
            report['steps'].append(item);report['state']=mode;save()
            while child.poll() is None:time.sleep(2)
            item.update(state='finished' if child.returncode==0 else 'failed',exit_code=child.returncode);save()
            if child.returncode:raise RuntimeError('Original TGS '+mode+' failed; inspect '+str(log))
        result=read_json(directory/'status.json',{});audit=read_json(directory/'trajectory-audit.json',{})
        if not audit.get('passed'):raise ValueError('Original TGS trajectory evidence was not independently checked')
        report.update(state='checked',controls=result['controls'],task_success=audit.get('task_success',False),
            lift_retained_to_episode_end=audit.get('lift_retained_to_episode_end',False),
            original_adaptive_task_execution_verified=True,
            remaining='Original task success and sustained holding, training, original Isaac bindings and complete SDK fidelity')
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:save()
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--id',required=True)
    run(parser.parse_args().id)
