import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import uuid
from datetime import datetime,timezone
from typing import Literal
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse,HTMLResponse,PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field
from ..paths import ROOT,OUTPUTS,ASSETS
from ..status import compatibility,read_json
from ..work_report import work_report
from ..comparison import hardware_devices,comparison_records
from ..job_runtime import spawn_job,finish_job,identity as new_identity
from ..history_report import history_report,source_report,SNAPSHOTS
from ..reproduction import report as reproduction_report
from ..evaluation_batches import batch_records

app=FastAPI(title='decPLM · Tenstorrent',version='0.1.0')
STATIC=Path(__file__).parent/'static'
app.mount('/static',StaticFiles(directory=STATIC),name='static')
OUTPUTS.mkdir(parents=True,exist_ok=True)
JOBS=OUTPUTS/'jobs';JOBS.mkdir(exist_ok=True)
launch_lock=threading.Lock()
processes={}


def now(): return datetime.now(timezone.utc).isoformat()


def atomic_json(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2));tmp.replace(path)


class JobRequest(BaseModel):
    kind:Literal['verify','eval','train']='verify'
    backend:Literal['cpu','ttnn','tt-xla']='tt-xla'
    num_envs:int=Field(default=4,ge=1,le=64)
    steps:int=Field(default=250,ge=1,le=100000)
    iterations:int=Field(default=3,ge=1,le=1000000)
    rollout_steps:int=Field(default=24,ge=4,le=512)
    epochs:int=Field(default=5,ge=1,le=20)
    minibatches:int=Field(default=4,ge=1,le=32)
    seed:int=42
    low_noise:bool=True
    reward_profile:Literal['finetune','finetune_plus_configured_constellation']='finetune'
    physics_engine:Literal['mujoco','physx']='physx'
    episode_seconds:float=Field(default=15.,ge=.02,le=120.)
    random_initial_episode_length:bool=True
    checkpoint_id:str|None=None
    device_id:int=Field(default=13,ge=0,le=31)
    checkpoint_every:int=Field(default=10,ge=1)
    eval_every:int=Field(default=0,ge=0)
    eval_steps:int=Field(default=750,ge=1,le=100000)


class ComparisonRequest(BaseModel):
    restart_of:str|None=Field(default=None,pattern=r'^[0-9]{8}T[0-9]{6}-[0-9a-f]{8}$')
    hybrid_device_id:int=5
    npu_device_id:int=13
    iterations:int=Field(default=1000,ge=1,le=1000000)
    num_envs:int=Field(default=4,ge=1,le=64)
    seed:int=42
    rollout_steps:int=Field(default=24,ge=4,le=512)
    epochs:int=Field(default=5,ge=1,le=20)
    minibatches:int=Field(default=4,ge=1,le=32)
    checkpoint_every:int=Field(default=10,ge=1)
    eval_every:int=Field(default=100,ge=1)
    eval_steps:int=Field(default=750,ge=1,le=100000)
    low_noise:bool=True
    reward_profile:Literal['finetune','finetune_plus_configured_constellation']='finetune'
    physics_engine:Literal['mujoco','physx']='physx'
    episode_seconds:float=Field(default=15.,ge=.02,le=120.)
    random_initial_episode_length:bool=True


from ..evaluation_metrics import transport_context


def job_record(directory):
    record=read_json(directory/'job.json',{})
    record['id']=directory.name
    record['progress']=read_json(directory/'status.json',{})
    record['result']=transport_context(read_json(directory/'result.json'),record.get('kind')=='eval')
    if record.get('status') in ('queued','running'):
        pid=record.get('pid')
        try:
            if pid is None: raise ProcessLookupError()
            os.kill(pid,0)
        except ProcessLookupError:
            record['status']='completed' if record['result'] is not None else 'interrupted'
    metrics=[]
    try:
        for line in (directory/'metrics.jsonl').read_text().splitlines()[-300:]:
            try: metrics.append(json.loads(line))
            except ValueError: pass
    except OSError: pass
    record['metrics']=metrics
    record['evaluations']=[transport_context(value,record.get('kind')=='train') for value in read_json(directory/'evaluations.json',[])]
    if record.get('status')=='running':
        # 별도 평가 Reporter가 기록하는 실제 step을 보여 준다.
        # 부모 학습 status가 마지막 optimizer update에 머물러 있어도 구분된다.
        for path in sorted((directory/'evaluations').glob('iteration-*/status.json'),reverse=True):
            child=read_json(path,{})
            if child.get('status')=='running':
                parent=record['progress'];record['progress']={**parent,**child,
                    'phase':'중간 평가 / '+child.get('phase','진행 중'),'iteration':parent.get('iteration')}
                break
    return record


def list_jobs():
    return [job_record(p) for p in sorted(JOBS.iterdir(),reverse=True) if p.is_dir() and (p/'job.json').exists()]



@app.get('/',response_class=HTMLResponse)
def index(): return (STATIC/'index.html').read_text()


@app.get('/api/health')
def health(): return {'status':'ok','service':'FastAPI','time':now()}


@app.get('/api/compatibility')
def support(): return compatibility()


@app.get('/api/work-report')
def implementation_work(): return work_report()


@app.get('/api/reproduction')
def paper_reproduction():return reproduction_report()


@app.get('/api/history')
def implementation_history(): return history_report(jobs=list_jobs())


@app.get('/api/history/baseline')
def history_baseline(): return FileResponse(SNAPSHOTS/'manifest.json',media_type='application/json')


@app.get('/api/history/files/{file_id}')
def history_source(file_id:str):
    try:return source_report(file_id)
    except KeyError:raise HTTPException(404,detail='작업 기록에 등록된 코드 파일만 조회할 수 있습니다.')


@app.get('/api/history/files/{file_id}/raw',response_class=PlainTextResponse)
def history_source_raw(file_id:str):
    try:return source_report(file_id)['current_source']
    except KeyError:raise HTTPException(404,detail='작업 기록에 등록된 코드 파일만 조회할 수 있습니다.')


@app.get('/api/summary')
def summary():
    jobs=list_jobs()
    verification=next((j['result'] for j in jobs if j.get('kind')=='verify' and j.get('result') is not None),read_json(OUTPUTS/'verification/result.json'))
    evaluation=next((j['result'] for j in jobs if j.get('kind')=='eval' and j.get('result') is not None),read_json(OUTPUTS/'evaluation/result.json'))
    training=next((j['result'] for j in jobs if j.get('kind')=='train' and j.get('result') is not None),read_json(OUTPUTS/'training/result.json'))
    return {'title':'Decentralized Pinch · Lift · Move','hardware':{'architecture':'Blackhole','visible_device_nodes':len(list(Path('/dev/tenstorrent').glob('[0-9]*'))),'compute_device_id':0,'devices':hardware_devices()},'comparisons':comparison_records(),'models':[{'name':'상위 운반 정책','dimensions':[52,128,128,9]},{'name':'하위 보행 정책','dimensions':[45,128,128,128,12]},{'name':'학습 critic','dimensions':[104,128,128,1]}],'verification':verification,'evaluation':evaluation,'training':training,'xla_verification':read_json(OUTPUTS/'full_npu_verification/result.json',read_json(OUTPUTS/'xla_verification/result.json')),'jobs':jobs,'compatibility':compatibility(),'work_report':work_report(),'history':history_report(jobs=jobs),'reproduction':reproduction_report(),'initial_image':'/artifacts/initial_scene.png' if (OUTPUTS/'initial_scene.png').exists() else None,'time':now()}


@app.get('/api/jobs')
def jobs(): return list_jobs()


def check_device_available(backend,device_id):
    if backend=='cpu':return
    if device_id not in {r['device_id'] for r in hardware_devices()}:
        raise HTTPException(422,detail='존재하지 않는 NPU 장치입니다.')
    for batch in batch_records():
        if batch['status']=='running' and batch['backend']!='cpu' and batch['device_id']==device_id:
            raise HTTPException(409,detail=f'NPU {device_id}번은 논문 조건 대조 평가에서 사용 중입니다.')
    for comparison in comparison_records():
        if comparison['status']=='running' and device_id in [r['device_id'] for r in comparison['lanes']]:
            raise HTTPException(409,detail=f'NPU {device_id}번은 병렬 비교 실행에서 사용 중입니다.')
    for job in list_jobs():
        if job.get('status') in ('queued','running') and job.get('backend')!='cpu' and job.get('device_id',job.get('request',{}).get('device_id',0))==device_id:
            raise HTTPException(409,detail=f'NPU {device_id}번은 다른 작업에서 사용 중입니다. 다른 장치를 선택해 주세요.')


@app.get('/api/comparisons')
def comparisons():return comparison_records()


@app.post('/api/comparisons',status_code=202)
def create_comparison(request:ComparisonRequest):
    with launch_lock:
        if request.hybrid_device_id==request.npu_device_id:
            raise HTTPException(422,detail='서로 다른 두 장치를 선택해 주세요.')
        devices={r['device_id']:r for r in hardware_devices()}
        for device in [request.hybrid_device_id,request.npu_device_id]:
            if devices.get(device,{}).get('current_link_width')!=8:
                raise HTTPException(422,detail=f'NPU {device}번의 현재 PCIe 연결이 x8이 아닙니다.')
            check_device_available('ttnn',device)
        if request.minibatches>request.num_envs*2*request.rollout_steps:
            raise HTTPException(422,detail='미니배치 수가 rollout sample 수보다 큽니다.')
        previous=None
        if request.restart_of:
            previous=next((r for r in comparison_records() if r['id']==request.restart_of),None)
            if previous is None:raise HTTPException(404,detail='이전 비교 실행을 찾을 수 없습니다.')
            if previous['status']=='running':raise HTTPException(409,detail='실행 중인 비교를 먼저 중지해 주세요.')
        identity=new_identity();directory=OUTPUTS/'comparisons'/identity;directory.mkdir(parents=True)
        config=request.model_dump(exclude={'hybrid_device_id','npu_device_id','restart_of'})
        record={'id':identity,'status':'running','phase':'starting','created_at':now(),'config':config,
                'lanes':[{'label':'기존 하이브리드','backend':'ttnn','device_id':request.hybrid_device_id},
                         {'label':'NPU only','backend':'tt-xla','device_id':request.npu_device_id}]}
        if previous:
            record.update(restart_of=previous['id'],recovery_note='이전 비교 파일을 보존하고 원본 가중치·체크포인트 Adam 및 선택한 보상 프로필로 새 비교를 시작했습니다. 이전 실행의 수치·실패 기록은 해당 비교에 남아 있습니다.')
        path=directory/'comparison.json';atomic_json(path,record)
        log=(directory/'supervisor.log').open('w')
        try:
            process=subprocess.Popen([str(ROOT/'.venv-tt/bin/python'),'-u','-m','decplm_mujoco.comparison',str(path)],
                                     cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            record['pid']=process.pid;atomic_json(path,record)
        finally:log.close()
        return record


@app.post('/api/comparisons/{identity}/stop')
def stop_comparison(identity:str):
    record=next((r for r in comparison_records() if r['id']==identity),None)
    if not record or record['status']!='running':raise HTTPException(409,detail='진행 중인 비교 실행이 아닙니다.')
    os.kill(record['pid'],signal.SIGINT)
    return {'status':'stop_requested','id':identity}


@app.post('/api/jobs',status_code=202)
def create_job(request:JobRequest):
    with launch_lock:
        check_device_available(request.backend,request.device_id)
        if request.kind=='train' and request.minibatches>request.num_envs*2*request.rollout_steps:
            raise HTTPException(422,detail='미니배치 수가 rollout sample 수보다 큽니다.')
        checkpoint=None
        if request.checkpoint_id:
            import re
            if not re.fullmatch(r'[0-9]{8}T[0-9]{6}-[0-9a-f]{8}',request.checkpoint_id):
                raise HTTPException(422,detail='유효한 학습 작업 ID를 선택해 주세요.')
            checkpoint=JOBS/request.checkpoint_id/'checkpoint.pt'
            if not checkpoint.is_file():raise HTTPException(404,detail='학습 체크포인트를 찾을 수 없습니다.')
        handle=spawn_job(request.model_dump(),checkpoint=checkpoint)
        process,log,metadata,directory=handle
        processes[metadata['id']]=process
        def monitor():
            finish_job(handle);processes.pop(metadata['id'],None)
        threading.Thread(target=monitor,daemon=True).start()
        return metadata


@app.get('/api/jobs/{identity}')
def get_job(identity:str):
    if '/' in identity or '..' in identity: raise HTTPException(404)
    directory=JOBS/identity
    if not (directory/'job.json').exists(): raise HTTPException(404)
    return job_record(directory)


@app.post('/api/jobs/{identity}/stop')
def stop_job(identity:str):
    process=processes.get(identity)
    if process is None or process.poll() is not None: raise HTTPException(409,detail='현재 서버가 관리하는 실행 중인 작업이 아닙니다.')
    os.killpg(process.pid,signal.SIGINT)
    return {'status':'stop_requested','id':identity}


@app.get('/api/evidence/{name}')
def evidence(name:str):
    files={'asset':ASSETS/'validation_audit.json','conversion':ASSETS/'conversion_audit.json','support':OUTPUTS/'support/evidence.json','mdp':OUTPUTS/'mdp_spec.json','full-npu':OUTPUTS/'npu_training_validation.json'}
    path=files.get(name)
    if path is None or not path.exists(): raise HTTPException(404)
    return FileResponse(path,media_type='application/json',filename=path.name)


@app.get('/artifacts/{relative:path}')
def artifact(relative:str):
    path=(OUTPUTS/relative).resolve()
    try: path.relative_to(OUTPUTS.resolve())
    except ValueError: raise HTTPException(403)
    if not path.is_file(): raise HTTPException(404)
    return FileResponse(path)
