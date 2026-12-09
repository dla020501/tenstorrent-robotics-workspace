"""After the current episode finishes, validate speed kernels and run fresh."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request
from .storage import ROOT,read_json,write_json,now
from .decplm_jobs import read_rollout,ACTIVE


def run(source_run):
    root=ROOT/'outputs/tt_isaac/source_nominal/decplm';logs=ROOT/'outputs/tt_isaac/decplm'
    path=root/'velocity-limits/validation.json';previous=read_json(path,{})
    if previous.get('state') in ('waiting','running') and previous.get('pid'):
        proc=Path(f'/proc/{previous["pid"]}/stat')
        if proc.exists() and proc.read_text().split()[2]!='Z':raise RuntimeError('Speed validator already live')
    state={'state':'waiting','pid':os.getpid(),'source_run':source_run,'started_at':now(),
           'task_success':False,'steps':[],'scope':'Numerical validation followed by a new original-policy episode'}
    write_json(path,state)
    while True:
        prior=read_rollout(root/'rollouts'/source_run)
        if prior.get('state') not in ACTIVE:break
        proc=Path(f'/proc/{prior.get("pid")}/stat')
        if not proc.exists() or proc.read_text().split()[2]=='Z':
            prior=read_rollout(root/'rollouts'/source_run);break
        time.sleep(2)
    if prior.get('state')!='finished' or prior.get('controls')!=750:
        state.update(state='stopped',reason='Prior episode did not finish its requested 750 controls; do not replace a cancelled/failed job',updated_at=now())
        write_json(path,state);return
    # A terminal status is written before UMD cleanup; wait for the actual
    # process handle to disappear before any validator can acquire device 0.
    while True:
        proc=Path(f'/proc/{prior.get("pid")}/stat')
        if not proc.exists() or proc.read_text().split()[2]=='Z':break
        time.sleep(.2)
    state.update(state='running',previous_task_success=prior.get('task_success',False),updated_at=now());write_json(path,state)
    env={**os.environ,'TT_VISIBLE_DEVICES':'0','TT_ISAAC_DATA':str(root.parent),
         'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
    native=str(ROOT/'.venv/bin/python');mjx=str(ROOT/'.venv-mjx/bin/python')
    steps=[('velocity-limit-export',mjx,['tt_isaac.decplm_velocity_limits','export']),
           ('velocity-limit-native',native,['tt_isaac.decplm_velocity_limits','run']),
           ('world-speedlimits-native',native,['tt_isaac.decplm_world','--steps','8'])]
    try:
        for name,python,args in steps:
            extra={}
            if name=='world-speedlimits-native':
                extra={'TT_ISAAC_GRAPH_TRACE':'1','TT_ISAAC_COMPACT_CONTACTS':'1','TT_METAL_TRACE_ALLOC_TRACKING':'1',
                       'TT_ISAAC_BROADPHASE_VARIANT':'flat2d','TT_ISAAC_DYNAMICS_VARIANT':'flat2d',
                       'TT_ISAAC_JOINT_SPEED_LIMITS':'1','TT_ISAAC_AUDIT_BROADPHASE':'1'}
            with (logs/(name+'.log')).open('w') as output:
                child=subprocess.Popen([python,'-m',*args],cwd=ROOT,env={**env,**extra},stdout=output,stderr=subprocess.STDOUT)
                state.update(current_step=name,child_pid=child.pid,updated_at=now());write_json(path,state)
                print('START',name,child.pid,flush=True);code=child.wait()
            state['steps'].append({'name':name,'exit_code':code});state.update(child_pid=None,updated_at=now());write_json(path,state)
            if code:raise RuntimeError(f'{name} exited {code}')
        request={'controls':750,'render_every':25,'broadphase_variant':'flat2d','dynamics_variant':'flat2d',
                 'joint_speed_limits':True,'audit_broadphase':True,'broadphase_trace':False}
        req=urllib.request.Request('http://127.0.0.1:8010/api/decplm/rollouts',data=json.dumps(request).encode(),
                                   headers={'Content-Type':'application/json'},method='POST')
        with urllib.request.urlopen(req,timeout=15) as result:job=json.load(result)
        if not job.get('execution_configuration',{}).get('joint_speed_limits'):
            raise RuntimeError('Web launcher did not acknowledge the joint-speed configuration')
        state.update(state='validated',current_step=None,new_task=job,updated_at=now());write_json(path,state)
        write_json(logs/'latest-hull-rollout.json',{'id':job['id'],'state':job['state'],'recorded_at':now(),
                   'requested_controls':750,'fresh_with_joint_speed_limits':True})
        print('FRESH_TASK',job,flush=True)
    except Exception as error:
        state.update(state='failed',error=f'{type(error).__name__}: {error}',updated_at=now());write_json(path,state)
        raise


if __name__=='__main__':
    import re
    parser=argparse.ArgumentParser();parser.add_argument('--after',required=True);args=parser.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',args.after):parser.error('Invalid original run ID')
    run(args.after)
