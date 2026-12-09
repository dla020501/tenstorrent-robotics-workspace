"""Serial native learner export, kernel checks and original-task training.

Waits on the existing verified evaluation/training supervisor's actual process.
Any failed gate stops the sequence; it never restarts a task or changes physics.
"""
import argparse
import os
import re
from pathlib import Path
import subprocess
import sys
import time

from .storage import DATA,ROOT,read_json,write_json,now


def run(resume_training=None):
    if resume_training is not None and not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',resume_training):
        raise ValueError('Invalid completed native training identifier')
    root=DATA/'decplm';upstream=root/'coupled-followthrough.json'
    parent=read_json(upstream,{});pid=parent.get('pid')
    if not pid:raise ValueError('Require the existing full evaluation/original-training supervisor')
    path=root/'native-learner-followthrough.json'
    if path.exists():raise FileExistsError('Preserve existing native learner followthrough evidence')
    report={'state':'waiting_for_original_training','pid':os.getpid(),'upstream_pid':pid,
            'task_success':False,'full_goal_achieved':False,'steps':[],'started_at':now()}
    def save():write_json(path,{**report,'updated_at':now()})
    def parent_alive():
        try:command=Path(f'/proc/{pid}/cmdline').read_bytes()
        except FileNotFoundError:return False
        return b'tt_isaac.decplm_coupled_followthrough' in command
    def child(name,command):
        log=DATA.parent/'decplm'/f'{name}.log'
        with log.open('w') as stream:
            process=subprocess.Popen(command,cwd=ROOT,env={**os.environ,'TT_VISIBLE_DEVICES':'0',
                'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},stdout=stream,stderr=stream,start_new_session=True)
        stage={'name':name,'state':'running','pid':process.pid,'command':command,'log':str(log)}
        report['steps'].append(stage);report['state']=name;save()
        while process.poll() is None:time.sleep(2)
        stage.update(state='finished' if process.returncode==0 else 'failed',exit_code=process.returncode);save()
        if process.returncode:raise RuntimeError(name+' failed; inspect '+str(log))
    save()
    try:
        while parent_alive():
            current=read_json(upstream,{})
            report['verified_live_upstream']={'pid':pid,'state':current.get('state'),'observed_at':now()}
            save();time.sleep(5)
        parent=read_json(upstream,{})
        if not (parent.get('state')=='checked' and parent.get('nominal_evaluation_verified')
                and parent.get('original_training_verified') and parent.get('learner_cpu_reference_passed')):
            raise RuntimeError('Full original evaluation/training/reference predecessor did not pass')
        capture=root/'training'/parent['training_id']/'learner-capture'
        report['source_capture']=str(capture)
        if resume_training is None:
            child('coupled-actual-ppo-export',[str(ROOT/'.venv-mjx/bin/python'),'-m','tt_isaac.decplm_ppo',
                                              'export','--capture',str(capture)])
            child('coupled-actual-ppo-native',[sys.executable,'-m','tt_isaac.decplm_ppo','run','--capture',str(capture)])
        gate=read_json(capture/'native.json',{})
        if not gate.get('passed') or not gate.get('split_update_passed'):
            raise RuntimeError('Original-training native gradient/Adam gates failed')
        identifier=resume_training or 'runner-native-learner-01';training=root/'training'/identifier
        if resume_training is None and training.exists():raise FileExistsError('Preserve existing native training run')
        os.environ.update(TT_ISAAC_COUPLED_DRIVES='1',TT_ISAAC_JOINT_SPEED_LIMITS='1',
            TT_ISAAC_BROADPHASE_VARIANT='flat2d',TT_ISAAC_DYNAMICS_VARIANT='flat2d',
            TT_ISAAC_GRAPH_TRACE='1',TT_ISAAC_COMPACT_CONTACTS='1',TT_ISAAC_AUDIT_BROADPHASE='1',
            TT_ISAAC_TRACE_BROADPHASE='0',TT_METAL_TRACE_ALLOC_TRACKING='1')
        report['training_id']=identifier
        if resume_training is None:
            child('connected-native-learner-training',[sys.executable,'-m','tt_isaac.decplm_train',
                  '--id',identifier,'--iterations','1','--seed','42','--learner-backend','native-ttnn',
                  '--native-learner-capture',str(capture)])
        else:
            from .decplm_train import sources
            state=read_json(training/'status.json',{})
            records=read_json(training/'native-learner-updates/capture.json',{})
            if not (state.get('state')=='finished' and state.get('training_execution_verified')
                    and state.get('learner_backend')=='native-ttnn' and state.get('physics_backend')=='native-ttnn'
                    and state.get('physics_cpu_fallback') is False
                    and state.get('source_hashes')==sources('native-ttnn')
                    and state.get('native_learner_runtime',{}).get('graphs_sha256')==gate.get('graphs_sha256')
                    and records.get('config')==read_json(capture/'capture.json')):
                raise ValueError('Audit resume requires unchanged completed actual native training and its original gated source')
            try:
                if Path(f'/proc/{state["pid"]}/cmdline').read_bytes():
                    raise ValueError('Do not audit-resume a live training worker')
            except FileNotFoundError:pass
            report['resumed_completed_training']=identifier;save()
        child('connected-native-learner-audit',[str(ROOT/'.venv-mjx/bin/python'),'-m',
              'tt_isaac.decplm_native_learner_audit','--training',str(training)])
        checked=read_json(training/'native-learner-audit.json',{})
        if not checked.get('passed') or not checked.get('native_learner_execution_verified'):
            raise RuntimeError('Connected native learner independent audit failed')
        report.update(state='checked',native_learner_execution_verified=True,
                      remaining='CPU rollout sampling/storage/GAE, original physical domain randomization, batched scenes, learned-policy native evaluation and Isaac/PhysX fidelity remain incomplete')
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:save()
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume-training',help='Audit an unchanged completed native training run without executing it again')
    run(parser.parse_args().resume_training)
