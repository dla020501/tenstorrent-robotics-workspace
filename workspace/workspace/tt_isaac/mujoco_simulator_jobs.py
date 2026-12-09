"""Process-isolated jobs for the validated original-model batch simulator."""
import os,re,subprocess,sys
from pathlib import Path
from uuid import uuid4
from .storage import ROOT,now,read_json,write_json,device_lock_path

ACTIVE={'queued','initializing','running','auditing'}
def job_dir(data,identifier):
 if not re.fullmatch(r'[a-f0-9]{16}',identifier):raise ValueError('Unknown simulator run')
 path=Path(data)/'simulator-runs'/identifier
 if not (path/'request.json').is_file():raise ValueError('Unknown simulator run')
 return path

def read_job(data,identifier):
 p=job_dir(data,identifier);value=read_json(p/'status.json',{'state':'queued','passed':False})
 pid=read_json(p/'pid.json',{}).get('pid')
 if pid and value.get('state') in ACTIVE:
  try:
   state=Path(f'/proc/{pid}/stat').read_text().split()[2]
   command=Path(f'/proc/{pid}/cmdline').read_bytes()
   live=state!='Z' and b'tt_isaac.mujoco_simulator_worker' in command and identifier.encode() in command
  except (FileNotFoundError,ProcessLookupError):live=False
  if not live:value={**value,'state':'failed','passed':False,'error':'Simulator worker exited before reporting completion'}
 if value.get('state')=='completed':
  from .decplm_parameter_world import digest
  audit=p/'audit.json'
  if not audit.is_file() or value.get('audit_sha256')!=digest(audit):value={**value,'state':'failed','passed':False,'error':'Independent audit artifact is missing or changed'}
 return {'id':identifier,**{k:v for k,v in value.items() if k!='sources_sha256'}}

def launch(data,steps,children):
 import fcntl
 if type(steps) is not int or not 1<=steps<=64:raise ValueError('steps must be an integer from 1 through 64')
 data=Path(data);data.mkdir(parents=True,exist_ok=True)
 children[:]=[child for child in children if child.poll() is None]
 with (data/'simulator-launch.lock').open('a+') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX)
  for request in (data/'simulator-runs').glob('*/request.json'):
   if read_job(data,request.parent.name)['state'] in ACTIVE:raise BlockingIOError('A batch simulator run is already active')
  with device_lock_path().open('a+') as physical:fcntl.flock(physical,fcntl.LOCK_EX|fcntl.LOCK_NB)
  identifier=uuid4().hex[:16];p=data/'simulator-runs'/identifier;p.mkdir(parents=True)
  write_json(p/'request.json',dict(steps=steps,batch_size=16,engine='fp64-cached-v11',workload='original-model-control-reset-v1',created_at=now()))
  write_json(p/'status.json',dict(state='queued',passed=False,steps=steps,batch_size=16,created_at=now()))
  env={**os.environ,'TT_VISIBLE_DEVICES':'0','OPENBLAS_NUM_THREADS':'1','TT_METAL_TRACE_ALLOC_TRACKING':'1','TT_ISAAC_DATA':str(data/'source_nominal')}
  try:
   with (p/'worker.log').open('ab') as log:child=subprocess.Popen([str(ROOT/'.venv/bin/python'),'-m','tt_isaac.mujoco_simulator_worker_v11',str(data),identifier],cwd=ROOT,env=env,stdout=log,stderr=log,start_new_session=True)
  except BaseException as error:write_json(p/'status.json',dict(state='failed',passed=False,error=f'{type(error).__name__}: {error}',finished_at=now()));raise
  write_json(p/'pid.json',dict(pid=child.pid));children.append(child)
 return {'id':identifier,'state':'queued','steps':steps,'batch_size':16,'status_url':f'/api/decplm/simulator/runs/{identifier}'}
