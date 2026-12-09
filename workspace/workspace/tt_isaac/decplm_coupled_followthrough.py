"""Observe the actual full evaluation, then validate original training serially.

The same physical chip is never used by two jobs. No timeout restarts a live
worker; every subsequent stage requires its predecessor's successful evidence.
"""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from .storage import ROOT,DATA,read_json,write_json,now


def worker_alive(pid,identifier):
    try:command=Path(f'/proc/{pid}/cmdline').read_bytes()
    except FileNotFoundError:return False
    return b'tt_isaac.decplm_rollout' in command and identifier.encode() in command


def run(identifier,training_id):
    if any(not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',s) for s in (identifier,training_id)):
        raise ValueError('Invalid source or training identifier')
    root=DATA/'decplm';path=root/'coupled-followthrough.json'
    if path.exists():raise FileExistsError('Preserve the existing followthrough evidence')
    report={'state':'waiting_for_evaluation','pid':os.getpid(),'source_run':identifier,
            'training_id':training_id,'task_success':False,'full_goal_achieved':False,
            'started_at':now(),'steps':[]}
    source=root/'rollouts'/identifier
    initial=read_json(source/'status.json',{});pid=initial.get('pid')
    if not pid:raise ValueError('Require an existing original task worker')
    report['source_pid']=pid
    def save():write_json(path,{**report,'updated_at':now()})
    def child(label,command,log):
        with log.open('w') as stream:
            process=subprocess.Popen(command,cwd=ROOT,env={**os.environ,'TT_VISIBLE_DEVICES':'0',
                'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},stdout=stream,stderr=stream,
                start_new_session=True)
        step={'name':label,'pid':process.pid,'log':str(log),'command':command,'state':'running'}
        report['steps'].append(step);report['state']=label;save()
        while process.poll() is None:time.sleep(2)
        step.update(state='finished' if process.returncode==0 else 'failed',exit_code=process.returncode)
        save()
        if process.returncode:raise RuntimeError(label+' failed; inspect '+str(log))
    save()
    try:
        while worker_alive(pid,identifier):
            current=read_json(source/'status.json',{})
            report['verified_live_evaluation']={'pid':pid,'controls':current.get('controls'),
                                              'observed_at':now(),'state':current.get('state')}
            save();time.sleep(5)
        final=read_json(source/'status.json',{})
        from .decplm_trajectory_audit import run as audit
        checked=audit(root,identifier)
        report['evaluation_audit']={k:v for k,v in checked.items() if k!='physics_contract'};save()
        if not (final.get('state')=='finished' and final.get('controls')==750
                and checked['passed'] and checked['task_success']):
            raise RuntimeError('Full 750-control nominal evaluation has not passed; training not launched')
        report['nominal_evaluation_verified']=True
        directory=root/'training'/training_id
        if directory.exists():raise FileExistsError('Preserve existing original training evidence')
        log_root=DATA.parent/'decplm';log_root.mkdir(exist_ok=True)
        os.environ.update(TT_ISAAC_COUPLED_DRIVES='1',TT_ISAAC_JOINT_SPEED_LIMITS='1',
            TT_ISAAC_BROADPHASE_VARIANT='flat2d',TT_ISAAC_DYNAMICS_VARIANT='flat2d',
            TT_ISAAC_GRAPH_TRACE='1',TT_ISAAC_COMPACT_CONTACTS='1',TT_ISAAC_AUDIT_BROADPHASE='1',
            TT_ISAAC_TRACE_BROADPHASE='0',TT_METAL_TRACE_ALLOC_TRACKING='1')
        child('original_training',[sys.executable,'-m','tt_isaac.decplm_train','--id',training_id,
              '--iterations','1','--seed','42','--capture-learner-batches'],
              log_root/'coupled-original-training-01.log')
        training=read_json(directory/'status.json',{})
        if not (training.get('training_execution_verified') and training.get('physics_cpu_fallback') is False
                and training.get('execution_configuration',{}).get('coupled_drives')
                and training.get('optimizer_updates')==20):
            raise RuntimeError('Original training execution did not pass its native-physics contract')
        report['original_training_verified']=True;save()
        child('learner_cpu_reference',[str(ROOT/'.venv-mjx/bin/python'),'-m','tt_isaac.decplm_ppo','reference',
              '--capture',str(directory/'learner-capture')],log_root/'coupled-actual-ppo-reference.log')
        reference=read_json(directory/'learner-capture/reference.json',{})
        if not reference.get('passed') or not reference.get('source_is_native_training'):
            raise RuntimeError('Actual native-training PPO reference gate failed')
        report.update(state='checked',learner_cpu_reference_passed=True,
                      remaining='Native PPO export/backprop/Adam validation, randomized properties, batched training and Isaac feature fidelity remain incomplete')
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:save()
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True)
    parser.add_argument('--training-id',required=True);args=parser.parse_args()
    run(args.run,args.training_id)
