"""Process metadata for original-policy runs; this module never opens an NPU."""
import hashlib
import os
import re
from pathlib import Path

from .storage import now, read_json, write_json

ACTIVE = {'starting', 'initializing', 'running', 'cancelling'}


def rollout_dir(data, identifier):
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}', identifier):
        raise ValueError('Unknown rollout')
    return data/'source_nominal'/'decplm'/'rollouts'/identifier


def read_rollout(path):
    state = read_json(path/'status.json')
    if state is None:
        pending=read_json(path/'launch.json',{})
        state=pending if pending.get('kind') in {'source-tgs-web-launch-v1','mujoco-ground-task-launch-v1','mujoco-g29-task-launch-v1','mujoco-box-task-launch-v1'} else {}
    if state.get('state') in ACTIVE and state.get('pid'):
        try:
            os.kill(state['pid'], 0)
            if Path(f'/proc/{state["pid"]}/stat').read_text().split()[2] == 'Z':
                raise ProcessLookupError
        except (ProcessLookupError, FileNotFoundError):
            state.update(state='failed', error='Rollout worker exited before completion', updated_at=now())
            write_json(path/'status.json', state)
    audit = read_json(path/'trajectory-audit.json')
    if audit is not None:
        state = {**state, 'trajectory_audit': audit}
    prefix=read_json(path/'live-trajectory-audit.json')
    if prefix is not None:
        state={**state,'live_trajectory_audit':{k:v for k,v in prefix.items() if k!='outputs_sha256'}}
    watcher=read_json(path/'prefix-audit-followthrough.json')
    if watcher is not None:
        try:
            command=Path(f'/proc/{watcher.get("pid")}/cmdline').read_bytes()
            live=b'tt_isaac.decplm_tgs_live_watch' in command and state.get('id','').encode() in command
        except FileNotFoundError:live=False
        state={**state,'prefix_audit_watcher':{**watcher,'live':live}}
    events=read_json(path/'interval-event-audit.json')
    if events is not None:state={**state,'interval_event_audit':{k:v for k,v in events.items() if k!='samples'}}
    if (path/'task-contract.json').is_file():
        from .mujoco_task_status import read_run
        task=read_run(path)
        if task is not None:state={**state,'mujoco_task':task}
    boundary = read_json(path/'boundary-audit.json')
    if boundary is not None:
        samples=boundary.get('samples',[])
        state={**state,'boundary_audit':{
            **{key:value for key,value in boundary.items() if key!='samples'},
            'sample_count':len(samples),
            'maximum_arm_motor_torque_Nm':max((r['max_arm_motor_torque_Nm'] for r in samples),default=None),
            'maximum_speed_excess_rad_s':max((r['speed_excess_rad_s'] for r in samples),default=None)}}
    window = read_json(path/'live-lift-window-audit.json')
    if window is not None:
        state={**state,'live_lift_window_audit':{key:value for key,value in window.items() if key!='samples'}}
    return state


def recent_rollouts(data):
    directory = data/'source_nominal'/'decplm'/'rollouts'
    paths=list(directory.glob('*/status.json'))+list(directory.glob('*/launch.json'))
    newest={}
    for path in paths:newest[path.parent]=max(newest.get(path.parent,0),path.stat().st_mtime)
    directories=sorted(newest,key=newest.get,reverse=True)
    return [read_rollout(path) for path in directories[:10]]


def read_training(path):
    state=read_json(path/'status.json',{})
    if state.get('state') in ACTIVE and state.get('pid'):
        try:
            command=Path(f'/proc/{state["pid"]}/cmdline').read_bytes()
            if b'tt_isaac.decplm_train' not in command or str(state.get('id','')).encode() not in command:
                raise ProcessLookupError
        except (ProcessLookupError,FileNotFoundError):
            state.update(state='failed',error='Training worker exited before completion',updated_at=now())
            write_json(path/'status.json',state)
    audit=read_json(path/'native-learner-audit.json')
    if audit is not None:
        state={**state,'native_learner_audit':audit}
        from .jax_ppo import POLICY
        mirror=audit.get('checkpoint_mirror',{})
        checkpoint=path/'runner/model_latest.pt'
        verified=(state.get('state')=='finished' and state.get('learner_backend')=='native-ttnn'
                  and state.get('physics_backend')=='native-ttnn' and state.get('physics_cpu_fallback') is False
                  and state.get('training_execution_verified') is True and audit.get('policy')==POLICY
                  and audit.get('passed') and audit.get('native_learner_execution_verified')
                  and audit.get('source_run')==state.get('id')
                  and len(audit.get('cases',[]))==state.get('optimizer_updates')
                  and mirror.get('parameters_and_adam_state_exact') is True and mirror.get('passed') is True
                  and checkpoint.is_file()
                  and hashlib.sha256(checkpoint.read_bytes()).hexdigest()==mirror.get('sha256'))
        state['native_learner_execution_verified']=bool(verified)
    return state


def read_training_repair(data):
    value=read_json(data/'source_nominal/decplm/training-g138-repair.json')
    if value is None:return None
    live=False
    if value.get('state') not in {'failed','training_restarted'} and value.get('pid'):
        try:live=b'tt_isaac.decplm_g138_repair' in Path(f'/proc/{value["pid"]}/cmdline').read_bytes()
        except FileNotFoundError:pass
    return {**value,'live':live}


def read_native_learner_followthrough(data):
    value=read_json(data/'source_nominal/decplm/native-learner-followthrough.json')
    if value is None:return None
    live=False
    if value.get('state') not in {'checked','failed'} and value.get('pid'):
        try:
            live=b'tt_isaac.decplm_native_learner_followthrough' in Path(f'/proc/{value["pid"]}/cmdline').read_bytes()
        except FileNotFoundError:pass
    return {**value,'live':live}


def read_parameter_validation_owners(data):
    result=[]
    for component,name,module in (
        ('core','parameterized-core/followthrough.json','tt_isaac.decplm_parameter_followthrough'),
        ('operators','parameterized-operators-followthrough.json','tt_isaac.decplm_parameter_operator_followthrough'),
        ('connected','parameterized-connected/native.json','tt_isaac.decplm_parameter_connected'),
        ('training','parameterized-training-followthrough.json','tt_isaac.decplm_parameter_training_followthrough'),
        ('wrenches','interval-wrenches/connected/native.json','tt_isaac.decplm_wrench_connected'),
        ('materials','materials/followthrough.json','tt_isaac.decplm_material_followthrough'),
        ('patches','tgs-contact/followthrough.json','tt_isaac.decplm_patch_followthrough'),
        ('tgs_rows','tgs-rows/followthrough.json','tt_isaac.decplm_tgs_row_followthrough'),
        ('tgs_island','tgs-island/followthrough.json','tt_isaac.decplm_tgs_island_followthrough'),
        ('tgs_connected','tgs-island/connected/followthrough.json','tt_isaac.decplm_tgs_connected_followthrough'),
        ('tgs_task','tgs-island/task-followthrough.json','tt_isaac.decplm_tgs_task_followthrough'),
        ('tgs_variable','tgs-variable-frame/followthrough.json','tt_isaac.decplm_tgs_variable_followthrough'),
        ('tgs_sdk','tgs-sdk-profile/followthrough.json','tt_isaac.decplm_sdk_tgs_followthrough'),
        ('tgs_g33','tgs-island/g33-selected-followthrough.json','tt_isaac.decplm_tgs_g33_diagnostic')):
        value=read_json(data/'source_nominal/decplm'/name)
        if value is None:continue
        live=False
        if value.get('state') not in {'checked','failed','native_recorded'} and value.get('pid'):
            try:live=module.encode() in Path(f'/proc/{value["pid"]}/cmdline').read_bytes()
            except FileNotFoundError:pass
        result.append({**value,'component':component,'live':live})
    from .mujoco_performance_status import owners
    result.extend(owners(data))
    return result
