"""Audit the already-launched full original learned-policy interval-force run."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from .storage import DATA,ROOT,read_json,write_json,now
from .decplm_parameter_followthrough import alive


def run(identifier):
    directory=DATA/'decplm/rollouts'/identifier;status=read_json(directory/'status.json',{})
    pid=status.get('pid')
    if (not pid or not alive(pid,'tt_isaac.decplm_rollout')
            or status.get('execution_configuration',{}).get('physics_profile')!='mass-gains-events'
            or status.get('requested_controls')!=750):
        raise ValueError('Require the actual currently live full interval-force evaluation')
    path=DATA/'decplm/interval-wrenches/evaluation-followthrough.json'
    if path.exists():raise FileExistsError('Preserve existing evaluation controller evidence')
    report={'state':'waiting_for_full_evaluation','pid':os.getpid(),'evaluation_pid':pid,'rollout_id':identifier,
        'task_success':False,'full_goal_achieved':False,'original_domain_randomization_verified':False,
        'evaluation_execution_verified':False,'steps':[],'started_at':now()}
    def save():write_json(path,{**report,'updated_at':now()})
    def child(label,module):
        command=[str(Path(sys.executable)),'-m',module,'--run',identifier]
        log=directory/(label+'.log')
        with log.open('w') as stream:process=subprocess.Popen(command,cwd=ROOT,env={**os.environ,'TT_VISIBLE_DEVICES':'0'},stdout=stream,stderr=stream,start_new_session=True)
        item={'name':label,'pid':process.pid,'state':'running','command':command,'log':str(log)}
        report['steps'].append(item);report['state']=label;save()
        while process.poll() is None:time.sleep(2)
        item.update(state='finished' if process.returncode==0 else 'failed',exit_code=process.returncode);save()
        if process.returncode:raise RuntimeError(label+' failed; inspect '+str(log))
    save()
    try:
        while alive(pid,'tt_isaac.decplm_rollout'):
            status=read_json(directory/'status.json',{})
            report['verified_live_evaluation']={'pid':pid,'state':status.get('state'),'controls':status.get('controls'), 'observed_at':now()};save();time.sleep(5)
        status=read_json(directory/'status.json',{});learned=status.get('learned_policy_runtime',{})
        if not (status.get('state')=='finished' and status.get('controls')==750
                and status.get('completed_physics_steps')==3000 and status.get('physics_cpu_fallback') is False
                and learned.get('loaded_checkpoint_inference',{}).get('passed')
                and learned.get('upper_forward_calls',0)>=751
                and learned.get('physics_state_unchanged_during_attachment') is True):
            raise RuntimeError('Full actual native learned-policy interval evaluation did not complete')
        child('independent-trajectory-audit','tt_isaac.decplm_trajectory_audit')
        child('independent-interval-audit','tt_isaac.decplm_wrench_trajectory_audit')
        trajectory=read_json(directory/'trajectory-audit.json',{});events=read_json(directory/'interval-event-audit.json',{})
        if not (trajectory.get('passed') and trajectory.get('controls')==750
                and trajectory.get('policy_override')==status.get('policy_override')
                and events.get('passed') and events.get('controls')==750 and events.get('event_execution_verified')):
            raise RuntimeError('Full trajectory/interval evidence did not pass')
        report.update(state='checked',evaluation_execution_verified=True,interval_event_execution_verified=True,
            task_success=trajectory.get('task_success',False),lift_retained_to_episode_end=trajectory.get('lift_retained_to_episode_end',False),
            remaining='Material randomization, complete batched scenes/training, sustained holding and Isaac/PhysX fidelity remain unverified')
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:save()
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);args=parser.parse_args();run(args.run)
