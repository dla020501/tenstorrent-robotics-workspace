"""Validate mutable contact/controller operators after the current core owner."""
import os
from pathlib import Path
import subprocess
import sys
import time

from .storage import DATA,ROOT,read_json,write_json,now
from .decplm_parameter_followthrough import alive


def run():
    from .decplm_parameter_operators import checked
    checked('contacts');checked('mechanics')
    root=DATA/'decplm';parent_path=root/'parameterized-core/followthrough.json'
    parent=read_json(parent_path,{});pid=parent.get('pid')
    if not pid:raise ValueError('Require the existing mutable core validation owner')
    path=root/'parameterized-operators-followthrough.json'
    if path.exists():raise FileExistsError('Preserve existing mutable-operator validation evidence')
    report={'state':'waiting_for_parameter_core','pid':os.getpid(),'upstream_pid':pid,
        'steps':[],'task_success':False,'full_goal_achieved':False,
        'original_domain_randomization_verified':False,'started_at':now()}
    def save():write_json(path,{**report,'updated_at':now()})
    def child(component,mode,interpreter):
        label=f'{component}-{mode}';log=DATA.parent/'decplm'/f'parameter-operator-{label}.log'
        command=[str(interpreter),'-m','tt_isaac.decplm_parameter_operators',mode,'--component',component]
        with log.open('w') as stream:
            process=subprocess.Popen(command,cwd=ROOT,env={**os.environ,'TT_VISIBLE_DEVICES':'0',
                'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},stdout=stream,stderr=stream,start_new_session=True)
        stage={'name':label,'state':'running','pid':process.pid,'command':command,'log':str(log)}
        report['steps'].append(stage);report['state']=label;save()
        while process.poll() is None:time.sleep(2)
        stage.update(state='finished' if process.returncode==0 else 'failed',exit_code=process.returncode);save()
        if process.returncode:raise RuntimeError(label+' failed; inspect '+str(log))
    save()
    try:
        while alive(pid,'tt_isaac.decplm_parameter_followthrough'):
            current=read_json(parent_path,{})
            report['verified_live_upstream']={'pid':pid,'state':current.get('state'),'observed_at':now()};save();time.sleep(5)
        parent=read_json(parent_path,{})
        if parent.get('state')!='checked' or not parent.get('npu_parameter_core_verified'):
            raise RuntimeError('Actual complete-scene mutable core NPU gates have not passed')
        for component in ('contacts','mechanics'):
            checked(component)
            child(component,'export',ROOT/'.venv-mjx/bin/python')
            child(component,'run',Path(sys.executable))
            gate=read_json(root/f'parameterized-{component}/native.json',{})
            if not (gate.get('passed') and gate.get('npu_operator_execution_verified') and len(gate.get('cases',[]))==16):
                raise RuntimeError('Mutable '+component+' native execution gate failed')
        report.update(state='checked',npu_contact_and_gain_operators_verified=True,
            remaining='Connect model parameters, contact weights, motor gains and interval forces to complete runtime/reset/event/batched training; original DR/PhysX equivalence is not established by these numeric gates')
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:save()
    return report


if __name__=='__main__':run()
