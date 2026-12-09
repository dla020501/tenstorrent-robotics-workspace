"""Serialize native flat-2D gates and resume the actual saved task afterward."""
import argparse
import os
import re
import subprocess
import traceback
import urllib.request
import json
from .storage import ROOT,now,write_json,read_json


def run(source_run,controls=750,start_at=None):
    profile=ROOT/'outputs/tt_isaac/source_nominal'
    directory=profile/'decplm';logs=ROOT/'outputs/tt_isaac/decplm'
    path=directory/'flat2d-validation.json'
    previous=read_json(path,{})
    if previous:write_json(directory/'flat2d-validation-previous.json',previous)
    state={'state':'running','pid':os.getpid(),'started_at':now(),'source_run':source_run,'start_at':start_at,
           'task_success':False,'steps':[],'scope':'Native numerical gates; original task is resumed separately'}
    write_json(path,state)
    env={**os.environ,'TT_VISIBLE_DEVICES':'0','TT_ISAAC_DATA':str(profile),
         'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
    mjx=str(ROOT/'.venv-mjx/bin/python');native=str(ROOT/'.venv/bin/python')
    steps=[('broadphase-flat2d-native',native,['tt_isaac.decplm_broadphase','run','--variant','flat2d','--repeats','10']),
           ('pipeline-flat2d-export',mjx,['tt_isaac.decplm_pipeline','export','--variant','flat2d'])]
    steps.extend((f'pipeline-flat2d-case{case}',native,
                  ['tt_isaac.decplm_pipeline','run','--variant','flat2d','--case',str(case)]) for case in range(3))
    steps.extend([('implicit-flat2d-export',mjx,['tt_isaac.decplm_constraints','export','--part','implicit','--variant','flat2d']),
                  ('implicit-flat2d-native',native,['tt_isaac.decplm_constraints','run','--part','implicit','--variant','flat2d']),
                  ('world-flat2d-native',native,['tt_isaac.decplm_world','--steps','8']),
                  ('all-program-flat2d-replay',native,['tt_isaac.decplm_replay_probe','--run','policy-9678e7ef7f43407a',
                                                  '--cycles','100','--kinematic-inputs','--retain-broadphase'])])
    if start_at:
        selected=next((i for i,step in enumerate(steps) if step[0]==start_at),None)
        if selected is None:raise ValueError('Unknown validation start stage')
        steps=steps[selected:]
    validated=False
    try:
        for name,python,args in steps:
            extra={}
            if name in ('world-flat2d-native','all-program-flat2d-replay'):
                extra={'TT_ISAAC_GRAPH_TRACE':'1','TT_ISAAC_COMPACT_CONTACTS':'1','TT_METAL_TRACE_ALLOC_TRACKING':'1',
                       'TT_ISAAC_BROADPHASE_VARIANT':'flat2d','TT_ISAAC_DYNAMICS_VARIANT':'flat2d',
                       'TT_ISAAC_TRACE_BROADPHASE':'1','TT_ISAAC_AUDIT_BROADPHASE':'1'}
            log=logs/(name+'.log')
            with log.open('w') as output:
                child=subprocess.Popen([python,'-m',*args],cwd=ROOT,env={**env,**extra},stdout=output,stderr=subprocess.STDOUT)
                state.update(current_step=name,child_pid=child.pid,updated_at=now());write_json(path,state)
                print('START',name,child.pid,flush=True)
                code=child.wait()
            state['steps'].append({'name':name,'exit_code':code,'log':str(log.relative_to(ROOT))})
            state.update(updated_at=now(),child_pid=None);write_json(path,state)
            print('EXIT',name,code,flush=True)
            if code:raise RuntimeError(f'{name} exited {code}; see {log}')
        validated=True;state.update(state='validated',current_step=None)
    except Exception as error:
        state.update(state='failed',error=f'{type(error).__name__}: {error}')
        traceback.print_exc()
    finally:
        state.update(updated_at=now());write_json(path,state)
    # All validation subprocesses are terminal here. Each physical lock has
    # been released; resume only through the same launch/ownership guard as UI.
    request={'controls':controls,'render_every':25,'resume_from':source_run}
    if validated:
        request.update(broadphase_variant='flat2d',dynamics_variant='flat2d',
                       broadphase_trace=True,audit_broadphase=True)
    try:
        req=urllib.request.Request('http://127.0.0.1:8010/api/decplm/rollouts',
            data=json.dumps(request).encode(),headers={'Content-Type':'application/json'},method='POST')
        with urllib.request.urlopen(req,timeout=15) as response:job=json.load(response)
        if validated and job.get('execution_configuration',{}).get('dynamics_variant')!='flat2d':
            raise RuntimeError('Web launcher did not acknowledge the requested validated dynamics variant')
        state.update(resumed_job=job,updated_at=now());write_json(path,state)
        write_json(logs/'latest-hull-rollout.json',{'id':job['id'],'state':job['state'],
            'resumed_from':source_run,'requested_controls':controls,'recorded_at':now()})
        print('RESUMED',job,flush=True)
    except Exception as error:
        state.update(resume_error=f'{type(error).__name__}: {error}',updated_at=now());write_json(path,state)
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--resume-from',required=True)
    parser.add_argument('--controls',type=int,default=750)
    parser.add_argument('--start-at');args=parser.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',args.resume_from) or not 1<=args.controls<=1500:
        parser.error('Invalid original rollout parameters')
    run(args.resume_from,args.controls,args.start_at)
