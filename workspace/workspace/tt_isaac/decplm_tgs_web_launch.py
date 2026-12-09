"""FastAPI launch of the current verified continuous TGS task profile."""
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

from fastapi import HTTPException

from .storage import ROOT,write_json,now

PROFILE='source-tgs-materials-mass-gains-events'


def launch(request,data,children):
    if request.physics_profile!=PROFILE:
        raise HTTPException(422,'Source TGS runs use the original mass/gain/material/interval-event profile')
    if request.resume_from:
        raise HTTPException(422,'Source TGS requires a new episode; historical solver checkpoints cannot be resumed')
    if not request.policy_training_run:
        raise HTTPException(422,'Select a learned upper-policy checkpoint for the current source TGS evaluation')
    if request.controls>750:
        raise HTTPException(422,'The original source TGS episode supports at most 750 policy controls')
    if (not request.graph_trace or not request.compact_contacts or request.broadphase_trace
            or request.audit_broadphase or request.broadphase_variant!='flat2d' or request.dynamics_variant!='flat2d'
            or request.coupled_drives or request.joint_speed_limits or request.render_every!=10):
        raise HTTPException(422,'Source TGS uses its verified eager core and source-offset collision preset')
    profile=Path(data)/'source_nominal'
    env={**os.environ,'TT_ISAAC_DATA':str(profile),'TT_VISIBLE_DEVICES':'0',
        'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    # Worker modules select DATA at import time. A separate read-only process
    # checks the exact profile without mutating API globals or opening hardware.
    gate=[sys.executable,'-c','from tt_isaac.decplm_tgs_env import checked_connected; checked_connected()']
    try:checked=subprocess.run(gate,cwd=ROOT,env=env,capture_output=True,text=True,timeout=30)
    except (OSError,subprocess.TimeoutExpired) as error:
        raise HTTPException(503,'Source TGS validation could not be checked: '+str(error)) from error
    if checked.returncode:
        reason=(checked.stderr or checked.stdout).strip().splitlines()
        raise HTTPException(503,'Current continuous source TGS proof is required: '+(reason[-1] if reason else 'validation failed'))
    from .decplm_dynamic_policy import policy_descriptor
    try:selected=policy_descriptor(profile/'decplm',request.policy_training_run)
    except (ValueError,OSError,KeyError) as error:raise HTTPException(422,str(error)) from error
    identifier='policy-tgs-'+uuid4().hex[:16];directory=profile/'decplm/rollouts'/identifier
    directory.mkdir(parents=True)
    state=dict(kind='source-tgs-web-launch-v1',id=identifier,state='starting',controls=0,
        requested_controls=request.controls,task_success=False,checkpoint_resume_supported=False,
        started_at=now(),updated_at=now(),policy_override=selected,physics_profile=PROFILE,
        execution_configuration=dict(physics_backend='source-tgs',physics_profile=PROFILE,
            policy_training_run=request.policy_training_run),physics_cpu_fallback=False)
    # The physics worker owns status.json. A separate pending launch record
    # prevents a parent/child write race and preserves immutable run identity.
    write_json(directory/'launch.json',state)
    try:
        command=[sys.executable,'-m','tt_isaac.decplm_tgs_web_run','--id',identifier,
            '--controls',str(request.controls),'--policy-training-run',request.policy_training_run]
        with (directory/'supervisor.log').open('w') as stream:
            child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=stream,start_new_session=True)
        children.append(child);state.update(pid=child.pid,command=command);write_json(directory/'launch.json',state)
    except OSError as error:
        state.update(state='failed',error=str(error));write_json(directory/'launch.json',state)
        raise HTTPException(503,'Source TGS evaluation could not start') from error
    return state
