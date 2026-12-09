"""Launch the original-policy MuJoCo NPU preset from the existing FastAPI app."""
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

from fastapi import HTTPException

from .storage import ROOT,write_json,now


def launch(request,data,children):
    if (request.resume_from or request.policy_training_run or request.physics_profile!='nominal'
            or request.controls>750 or not request.graph_trace or not request.compact_contacts
            or request.broadphase_trace or request.audit_broadphase or request.coupled_drives or request.joint_speed_limits
            or request.broadphase_variant!='flat2d' or request.dynamics_variant!='flat2d'):
        raise HTTPException(422,'MuJoCo optimized task uses a new nominal episode, original checkpoints and its verified preset')
    profile=Path(data)/'source_nominal'
    from .mujoco_g29_task_status import current_failure
    failure=current_failure(data)
    if failure:raise HTTPException(503,'Original-policy physics audit failed for this backend; require a separately corrected backend: '+failure['id'])
    env={**os.environ,'TT_ISAAC_DATA':str(profile),'TT_VISIBLE_DEVICES':'0','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
        'TT_ISAAC_GRAPH_TRACE':'1','TT_ISAAC_COMPACT_CONTACTS':'1','TT_ISAAC_BROADPHASE_VARIANT':'flat2d','TT_ISAAC_DYNAMICS_VARIANT':'flat2d',
        'TT_ISAAC_TRACE_BROADPHASE':'0','TT_ISAAC_AUDIT_BROADPHASE':'0','TT_ISAAC_COUPLED_DRIVES':'0','TT_ISAAC_JOINT_SPEED_LIMITS':'0',
        'TT_METAL_TRACE_ALLOC_TRACKING':'1','PYTHONPATH':str(ROOT/'.venv-mjx/lib/python3.12/site-packages')}
    try:
        gate=subprocess.run([sys.executable,'-c','from tt_isaac.mujoco_g29_task_env import checked_ready; checked_ready()'],cwd=ROOT,env=env,capture_output=True,text=True,timeout=30)
    except (OSError,subprocess.TimeoutExpired) as error:raise HTTPException(503,'MuJoCo proof check failed: '+str(error)) from error
    if gate.returncode:
        reason=(gate.stderr or gate.stdout).strip().splitlines()
        raise HTTPException(503,'Current full-scene native MuJoCo proof required: '+(reason[-1] if reason else 'gate failed'))
    identifier='mujoco-policy-g29-'+uuid4().hex[:16];directory=profile/'decplm/rollouts'/identifier;directory.mkdir(parents=True)
    state=dict(kind='mujoco-g29-task-launch-v1',id=identifier,state='starting',controls=0,requested_controls=request.controls,
        task_success=False,checkpoint_resume_supported=False,started_at=now(),updated_at=now(),
        execution_configuration=dict(physics_backend='mujoco-g29',physics_profile='nominal'))
    write_json(directory/'launch.json',state)
    try:
        command=[sys.executable,'-m','tt_isaac.mujoco_g29_task_run','--id',identifier,'--controls',str(request.controls),'--render-every',str(request.render_every)]
        with (directory/'supervisor.log').open('x') as stream:
            child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=stream,start_new_session=True)
        children.append(child);state.update(pid=child.pid,command=command);write_json(directory/'launch.json',state)
    except OSError as error:
        state.update(state='failed',error=str(error));write_json(directory/'launch.json',state)
        raise HTTPException(503,'Original MuJoCo policy worker could not start') from error
    try:
        with (directory/'prefix-watch.log').open('x') as stream:
            observer=subprocess.Popen([sys.executable,'-m','tt_isaac.mujoco_g29_task_watch','--id',identifier],
                cwd=ROOT,env=env,stdout=stream,stderr=stream,start_new_session=True)
        children.append(observer);state['prefix_observer_pid']=observer.pid;write_json(directory/'launch.json',state)
    except OSError as error:
        state['prefix_observer_error']=str(error);write_json(directory/'launch.json',state)
    return state
