"""Supervise original-policy evaluation and read-only CPU auditing."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from .storage import DATA,ROOT,read_json,write_json,now
from .decplm_parameter_world import digest


def directory(identifier):
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',identifier):raise ValueError('Invalid original-policy run ID')
    return DATA/'decplm/rollouts'/identifier


def prepare(identifier,controls,render_every):
    from .mujoco_box_task_env import checked_ready,PROFILE
    e=checked_ready()
    if not 1<=controls<=750 or not 1<=render_every<=100:raise ValueError('Original episode supports1..750 controls')
    d=directory(identifier)
    if (d/'task-contract.json').exists():raise FileExistsError('Preserve original-policy contract')
    files=[ROOT/'tt_isaac/mujoco_nativeccd_runtime_world.py']
    files += [ROOT/'tt_isaac'/n for n in ('mujoco_box_task_env.py','mujoco_box_task_run.py','mujoco_box_task_rollout.py',
        'mujoco_box_task_checkpoint.py','mujoco_box_task_audit.py','decplm_env.py','decplm_control.py',
        'decplm_task_metrics.py','decplm_trajectory_audit.py','decplm_checkpoint.py','decplm_property_checkpoint.py')]
    root=DATA/'decplm'
    files.extend([root/'policy-weights.npz',ROOT/'Decentralized-Pinch-Lift-Move/decplm_mujoco/env.py',
        ROOT/'Decentralized-Pinch-Lift-Move/decplm_mujoco/math_utils.py',
        ROOT/'Decentralized-Pinch-Lift-Move/decplm_mujoco/convert_assets.py',
        root/'mujoco-performance/fullscene-ground-interleaved-01/ground.json'])
    files.extend(root/'control'/p/'codegen/graph_0/main.py' for p in ('high','low','controller'))
    files.extend(root/'mujoco-adaptive/nativeccd-ground-connected-v1'/n for n in ('contract.json','native.json'))
    files.extend(ROOT/'tt_isaac'/n for n in ('mujoco_box_task_prefix.py','mujoco_box_task_watch.py'))
    sources={**e['contract']['inputs_sha256'],**{str(p):digest(p) for p in files}}
    value=dict(id=identifier,backend=PROFILE,requested_controls=controls,render_every=render_every,
        inputs_sha256=sources,checkpoint_resume_supported=False,seed=42,physical_device=0,
        physics_cpu_fallback=False,isaac_kit_running=False,created_at=now(),task_success=False)
    write_json(d/'task-contract.json',value);return value


def checked_contract(identifier):
    c=read_json(directory(identifier)/'task-contract.json',{})
    if c.get('id')!=identifier or c.get('backend')!='mujoco-box-task-v1' or not c.get('inputs_sha256'):
        raise ValueError('Require original-policy MuJoCo task contract')
    for file,sha in c['inputs_sha256'].items():
        if not Path(file).is_file() or digest(file)!=sha:raise ValueError('MuJoCo task source/input changed: '+file)
    return c


def run(identifier,controls=750,render_every=25):
    d=directory(identifier)
    if not (d/'task-contract.json').exists():prepare(identifier,controls,render_every)
    c=checked_contract(identifier)
    if (controls,render_every)!=(c['requested_controls'],c['render_every']):raise ValueError('Task request differs from contract')
    path=d/'mujoco-followthrough.json'
    if path.exists():raise FileExistsError('Preserve previous original-policy execution')
    report=dict(state='starting',pid=os.getpid(),id=identifier,steps=[],requested_controls=controls,
        full_goal_achieved=False,task_success=False,started_at=now())
    def save():write_json(path,{**report,'updated_at':now()})
    save()
    try:
        for mode,module,python in [('run','tt_isaac.mujoco_box_task_rollout',Path(sys.executable)),
                ('audit','tt_isaac.mujoco_box_task_audit',ROOT/'.venv-mjx/bin/python')]:
            command=[str(python),'-m',module,'--id',identifier]
            if mode=='run':command+=['--controls',str(controls),'--render-every',str(render_every)]
            if mode=='audit' and not read_json(d/'status.json',{}).get('controls'):
                raise ValueError('No committed original-policy control is available for audit')
            with (d/('worker.log' if mode=='run' else 'mujoco-task-audit.log')).open('x') as stream:
                child=subprocess.Popen(command,cwd=ROOT,env={**os.environ,'TT_VISIBLE_DEVICES':'0',
                    'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','JAX_PLATFORMS':'cpu'},stdout=stream,stderr=stream,start_new_session=True)
            item=dict(name=mode,pid=child.pid,command=command,state='running')
            report['steps'].append(item);report['state']=mode;save()
            while child.poll() is None:time.sleep(2)
            item.update(exit_code=child.returncode,state='finished' if child.returncode==0 else 'failed');save()
            # A failed physics run still receives a read-only audit of every
            # committed original control. Never restart or overwrite it.
        status=read_json(d/'status.json',{});audit=read_json(d/'mujoco-task-audit.json',{})
        report.update(state='checked' if all(s['exit_code']==0 for s in report['steps']) and audit.get('passed') else 'failed',
            controls=status.get('controls'),complete_requested_controls=status.get('controls')==controls,
            task_success=audit.get('original_task_success_verified',False),audit_passed=audit.get('passed',False))
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:save()
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--id',required=True)
    parser.add_argument('--controls',type=int,default=750);parser.add_argument('--render-every',type=int,default=25)
    args=parser.parse_args();run(args.id,args.controls,args.render_every)
