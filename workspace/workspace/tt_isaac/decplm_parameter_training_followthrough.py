"""Complete the current mutable connected gate, then run original native PPO.

This uses partial physical randomization (mass and gains). No material/event,
large-batch or full original domain-randomization credit is assigned.
"""
import os
from pathlib import Path
import subprocess
import sys
import time

from .storage import DATA,ROOT,read_json,write_json,now
from .decplm_parameter_followthrough import alive


def run():
    root=DATA/'decplm';native_path=root/'parameterized-connected/native.json'
    native=read_json(native_path,{});owner=native.get('pid')
    if not owner or not alive(owner,'tt_isaac.decplm_parameter_connected'):
        raise ValueError('Require the currently live connected mutable world recording')
    path=root/'parameterized-training-followthrough.json'
    if path.exists():raise FileExistsError('Preserve prior mutable training controller evidence')
    identifier='runner-mutable-mass-gains-01'
    if (root/'training'/identifier).exists():raise FileExistsError('Never repeat the existing training ID')
    report={'state':'waiting_for_connected_recording','pid':os.getpid(),'upstream_pid':owner,
        'training_run':identifier,'steps':[],'started_at':now(),
        'task_success':False,'full_goal_achieved':False,'original_domain_randomization_verified':False,
        'scope':'Full original runner/native learner with startup mass/inertia and reset gains; materials, interval wrenches and batched scenes are not integrated'}
    def save():write_json(path,{**report,'updated_at':now()})
    def child(label,interpreter,module,arguments):
        log=DATA.parent/'decplm'/f'parameter-{label}.log'
        command=[str(interpreter),'-m',module,*arguments]
        with log.open('w') as stream:
            process=subprocess.Popen(command,cwd=ROOT,env={**os.environ,'TT_VISIBLE_DEVICES':'0',
                'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},stdout=stream,stderr=stream,start_new_session=True)
        step={'name':label,'pid':process.pid,'state':'running','command':command,'log':str(log)}
        report['steps'].append(step);report['state']=label;save()
        while process.poll() is None:time.sleep(2)
        step.update(state='finished' if process.returncode==0 else 'failed',exit_code=process.returncode);save()
        if process.returncode:raise RuntimeError(label+' failed; inspect '+str(log))
    save()
    try:
        while alive(owner,'tt_isaac.decplm_parameter_connected'):
            current=read_json(native_path,{})
            report['verified_live_recording']={'pid':owner,'state':current.get('state'),'steps':len(current.get('steps',[])),'observed_at':now()}
            save();time.sleep(5)
        native=read_json(native_path,{})
        if native.get('state')!='native_recorded':raise RuntimeError('Connected native recording did not complete')
        child('connected-compare',ROOT/'.venv-mjx/bin/python','tt_isaac.decplm_parameter_connected',['compare'])
        from .decplm_parameter_env import checked_connected
        checked_connected()
        capture=root/'training/runner-coupled-startup-02/learner-capture'
        child('mutable-native-training',Path(sys.executable),'tt_isaac.decplm_train',[
            '--id',identifier,'--iterations','1','--seed','42','--physics-profile','mass-gains',
            '--learner-backend','native-ttnn','--native-learner-capture',str(capture)])
        child('mutable-native-learner-audit',ROOT/'.venv-mjx/bin/python','tt_isaac.decplm_native_learner_audit',[
            '--training',str(root/'training'/identifier)])
        from .decplm_jobs import read_training
        training=read_training(root/'training'/identifier)
        if not (training.get('state')=='finished' and training.get('training_execution_verified')
                and training.get('native_learner_execution_verified') and training.get('optimizer_updates')==20
                and training.get('completed_physics_steps',0)>=96
                and training.get('physics_profile')=='mass-gains' and training.get('physical_properties')):
            raise RuntimeError('Actual original mutable native training/audit gate failed')
        report.update(state='checked',partial_mass_gain_native_training_verified=True,
            remaining='Full original material/interval events, full randomized task evaluation, batched training and Isaac fidelity remain unverified')
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:save()
    return report


if __name__=='__main__':run()
