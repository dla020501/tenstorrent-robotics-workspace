"""Validate live-weight inference and evaluate the actual native-trained policy."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import Request,urlopen

from .storage import DATA,ROOT,read_json,write_json,now


def verify_full_evaluation(final, checked, training_run):
    """A valid audit of a stopped prefix does not prove a full evaluation."""
    runtime=final.get('learned_policy_runtime') or {}
    if not (final.get('state')=='finished' and final.get('requested_controls')==750
            and final.get('controls')==750 and final.get('completed_physics_steps')==3000
            and final.get('physics_backend')=='native-ttnn'
            and final.get('policy_backend')=='native-ttnn'
            and final.get('physics_cpu_fallback') is False
            and checked.get('passed') is True and checked.get('controls')==750
            and checked.get('source_run')==final.get('id')):
        raise RuntimeError('Learned evaluation requires all 750 controls and 3000 native physics steps with an independent audit')
    selected=final.get('policy_override') or {}
    if not (selected.get('training_run')==training_run
            and selected==checked.get('policy_override')==runtime.get('policy_override')
            and runtime.get('policy_backend')=='native-ttnn'
            and runtime.get('upper_forward_calls',0)>=751
            and runtime.get('physics_state_unchanged_during_attachment') is True
            and runtime.get('loaded_checkpoint_inference',{}).get('passed') is True):
        raise RuntimeError('Learned evaluation requires matching selected-checkpoint native inference throughout the full episode')


def run():
    root=DATA/'decplm';parent_path=root/'native-learner-followthrough.json'
    parent=read_json(parent_path,{});pid=parent.get('pid')
    if not pid:raise ValueError('Require the native learner validation supervisor')
    path=root/'learned-policy-followthrough.json'
    if path.exists():raise FileExistsError('Preserve existing learned-policy evaluation evidence')
    report={'state':'waiting_for_native_learner','pid':os.getpid(),'upstream_pid':pid,'steps':[],
            'task_success':False,'full_goal_achieved':False,'started_at':now()}
    def save():write_json(path,{**report,'updated_at':now()})
    def alive(owner,module):
        try:command=Path(f'/proc/{owner}/cmdline').read_bytes()
        except FileNotFoundError:return False
        return module.encode() in command
    def child(name,command):
        log=DATA.parent/'decplm'/f'{name}.log'
        with log.open('w') as stream:
            process=subprocess.Popen(command,cwd=ROOT,env={**os.environ,'TT_VISIBLE_DEVICES':'0',
                'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},stdout=stream,stderr=stream,start_new_session=True)
        stage={'name':name,'pid':process.pid,'state':'running','log':str(log)}
        report['steps'].append(stage);report['state']=name;save()
        while process.poll() is None:time.sleep(2)
        stage.update(state='finished' if process.returncode==0 else 'failed',exit_code=process.returncode);save()
        if process.returncode:raise RuntimeError(name+' failed; inspect '+str(log))
    save()
    try:
        while alive(pid,'tt_isaac.decplm_native_learner_followthrough'):
            current=read_json(parent_path,{})
            report['verified_live_upstream']={'pid':pid,'state':current.get('state'),'observed_at':now()}
            save();time.sleep(5)
        parent=read_json(parent_path,{})
        if parent.get('state')!='checked' or not parent.get('native_learner_execution_verified'):
            raise RuntimeError('Actual native learner and its independent audit did not pass')
        report['policy_training_run']=parent['training_id']
        child('dynamic-policy-fixtures',[sys.executable,'-m','tt_isaac.decplm_dynamic_policy','fixtures',
                                        '--training-run',parent['training_id']])
        child('dynamic-policy-reference',[str(ROOT/'.venv-mjx/bin/python'),'-m','tt_isaac.decplm_dynamic_policy','reference'])
        child('dynamic-policy-export',[str(ROOT/'.venv-mjx/bin/python'),'-m','tt_isaac.decplm_dynamic_policy','export'])
        child('dynamic-policy-native',[sys.executable,'-m','tt_isaac.decplm_dynamic_policy','run'])
        if not read_json(root/'dynamic-policy/native.json',{}).get('passed'):
            raise RuntimeError('Live-weight actor inference has not passed')
        payload={'controls':750,'render_every':25,'joint_speed_limits':True,'coupled_drives':True,
                 'broadphase_variant':'flat2d','dynamics_variant':'flat2d','audit_broadphase':True,
                 'broadphase_trace':False,'policy_training_run':parent['training_id']}
        request=Request('http://127.0.0.1:8010/api/decplm/rollouts',data=json.dumps(payload).encode(),
                        headers={'Content-Type':'application/json'})
        with urlopen(request,timeout=60) as response:job=json.load(response)
        if job.get('policy_override',{}).get('training_run')!=parent['training_id']:
            raise RuntimeError('HTTP launcher did not select the actual learned checkpoint')
        report.update(state='learned_policy_evaluation',rollout_id=job['id'],rollout_pid=job['pid']);save()
        directory=root/'rollouts'/job['id']
        while alive(job['pid'],'tt_isaac.decplm_rollout'):
            current=read_json(directory/'status.json',{})
            report['verified_live_evaluation']={'pid':job['pid'],'controls':current.get('controls'),'observed_at':now()}
            save();time.sleep(5)
        final=read_json(directory/'status.json',{})
        from .decplm_trajectory_audit import run as audit
        checked=audit(root,job['id'])
        report.update(evaluation_audit=checked,controls=checked['controls'],
                      evaluation_terminal_state=final.get('state'),
                      learned_policy_task_success=checked['task_success'])
        save()
        verify_full_evaluation(final,checked,parent['training_id'])
        report.update(state='evaluated',evaluation_execution_verified=True,
                      remaining='Full physical domain randomization/batched scenes, all-NPU rollout/GAE, sustained holding and Isaac/PhysX/Kit fidelity remain incomplete')
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:save()
    return report


if __name__=='__main__':run()
