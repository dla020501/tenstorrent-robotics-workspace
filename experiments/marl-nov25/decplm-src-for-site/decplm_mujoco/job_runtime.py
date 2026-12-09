"""웹과 비교 실행기가 공유하는 독립 프로세스 실행·기록 함수."""
import os
import subprocess
import uuid
from datetime import datetime, timezone
from .paths import ROOT, OUTPUTS
from .report import atomic_json


def now():
    return datetime.now(timezone.utc).isoformat()


def identity():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'-'+uuid.uuid4().hex[:8]


def interpreter(backend):
    env=os.environ.copy()
    env.update(PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1')
    env.setdefault('LP_NUM_THREADS','4')
    if backend=='tt-xla':
        env['PYTHONPATH']=str(ROOT)+os.pathsep+str(ROOT/'.venv-tt/lib/python3.12/site-packages')
        env.update(PJRT_DEVICE='TT',XLA_STABLEHLO_COMPILE='1')
        return '/opt/venvs/forge/bin/python',env
    return str(ROOT/'.venv-tt/bin/python'),env


def spawn_job(request, checkpoint=None, comparison_id=None):
    """장치 번호를 명시하고, 종료 후에도 웹에서 읽을 수 있는 기록을 남긴다."""
    job_id=identity();directory=OUTPUTS/'jobs'/job_id
    directory.mkdir(parents=True)
    binary,env=interpreter(request['backend'])
    args=[binary,'-u','-m','decplm_mujoco.cli',request['kind'],
          '--backend',request['backend'],'--device-id',str(request.get('device_id',0)),
          '--output-dir',str(directory),'--num-envs',str(request.get('num_envs',4)),
          '--seed',str(request.get('seed',42))]
    if not request.get('low_noise',True): args.append('--no-low-noise')
    if checkpoint: args+=['--checkpoint',str(checkpoint)]
    if request['kind'] in ('eval','train') and 'reward_profile' in request:
        args+=['--reward-profile',request['reward_profile']]
    if request['kind'] in ('eval','train'):
        for key in ['physics_engine','episode_seconds']:
            if key in request:args+=['--'+key.replace('_','-'),str(request[key])]
    if request['kind']=='eval': args+=['--steps',str(request.get('steps',750)),'--render']
    if request['kind']=='train':
        if not request.get('random_initial_episode_length',True):args.append('--no-random-initial-episode-length')
        for key in ['iterations','rollout_steps','epochs','minibatches','checkpoint_every','eval_every','eval_steps']:
            if key in request: args+=['--'+key.replace('_','-'),str(request[key])]
    metadata={'id':job_id,'kind':request['kind'],'backend':request['backend'],
              'device_id':request.get('device_id',0),'status':'queued','created_at':now(),
              'request':request,'comparison_id':comparison_id,'command':args}
    atomic_json(directory/'job.json',metadata)
    log=(directory/'process.log').open('w')
    try:
        process=subprocess.Popen(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    except Exception:
        log.close();metadata.update(status='failed',finished_at=now())
        atomic_json(directory/'job.json',metadata)
        raise
    metadata.update(status='running',pid=process.pid,started_at=now())
    atomic_json(directory/'job.json',metadata)
    return process,log,metadata,directory


def finish_job(handle):
    import json
    process,log,metadata,directory=handle
    code=process.wait();log.close()
    try: state=json.loads((directory/'status.json').read_text())
    except (OSError,ValueError): state={}
    metadata.update(status='stopped' if state.get('status')=='stopped' else ('completed' if code==0 else 'failed'),
                    returncode=code,finished_at=now())
    atomic_json(directory/'job.json',metadata)
    return metadata
