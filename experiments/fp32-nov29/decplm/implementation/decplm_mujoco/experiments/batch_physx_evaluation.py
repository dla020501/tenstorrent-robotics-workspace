"""여러 독립 PhysX 프로세스의 정책 요청을 한 NPU에서 모아 평가한다.

단일 episode와 같은 run_episode를 사용한다. 물리는 CPU, actor/locomotion 추론은
선택한 장치 하나가 담당한다. 미지원 연산·작업 예외는 실패로 남기고 중단한다.
"""
import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import signal
import time
import traceback
import numpy as np
import torch
from ..backend import Backend
from ..evaluation_batches import aggregate_episodes,batch_records
from ..job_runtime import now
from ..paths import ROOT,OUTPUTS,HIGH_CHECKPOINT,LOW_EXPORTED
from ..comparison import hardware_devices
from ..policy import load_policy,load_locomotion
from ..report import atomic_json
from .evaluate_physx_reference import run_episode
from .audit_material_contract import scene_material_contract


class PolicyClient:
    def __init__(self,connection):self.connection=connection;self.stats=None

    def predict(self,kind,inputs):
        self.connection.send({'type':'predict','kind':kind,'inputs':inputs})
        response=self.connection.recv()
        if not response['ok']:raise RuntimeError(response['error'])
        self.stats=response['statistics']
        return response['outputs']


def worker(connection,log_path):
    torch.set_num_threads(1)
    with Path(log_path).open('a',buffering=1) as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
        try:
            while True:
                task=connection.recv()
                if task is None:break
                args=argparse.Namespace(**task['args']);client=PolicyClient(connection)
                try:
                    result=run_episode(args,lambda x:client.predict('actor',x),lambda x:client.predict('lower',x),
                        lambda:client.stats,task['parameter_devices'])
                    connection.send({'type':'done','result':result,'episode':task['episode']})
                except BaseException:
                    connection.send({'type':'error','error':traceback.format_exc(),'episode':task['episode']});break
        finally:connection.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--scene',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,help='평가할 상위 정책. 생략하면 공개 사전학습 정책')
    parser.add_argument('--backend',choices=['cpu','ttnn','tt-xla'],default='cpu')
    parser.add_argument('--device-id',type=int,default=0)
    parser.add_argument('--episodes',type=int,default=500)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--seed',type=int,default=42000)
    parser.add_argument('--seconds',type=float,default=14.)
    parser.add_argument('--high-noise',choices=['released_finetune','released_nrobot'],default='released_finetune')
    parser.add_argument('--pose-mode',choices=['continuous','initial_2s'],default='continuous')
    parser.add_argument('--snapshot-manifest',type=Path,help='실행 코드/장면의 SHA가 일치해야 하는 보존 manifest')
    args=parser.parse_args()
    if args.episodes<1 or args.workers<1 or args.seconds<=5:parser.error('episodes/workers는 양수, seconds는 5초 초과여야 합니다.')
    if args.output.exists():parser.error('기존 평가를 덮어쓰지 않습니다. 새 output 경로를 지정하세요.')
    for record in batch_records():
        if args.backend!='cpu' and record['status']=='running' and record['backend']!='cpu' and record['device_id']==args.device_id:
            parser.error(f'NPU {args.device_id}번은 {record["id"]} 평가에서 사용 중입니다.')
    hardware=next((r for r in hardware_devices() if r['device_id']==args.device_id),None) if args.backend!='cpu' else None
    if args.backend!='cpu' and (hardware is None or hardware['current_link_width']!=8):
        parser.error('이 반복 평가는 실제 PCIe x8 연결 장치를 사용해야 합니다.')
    args.output.mkdir(parents=True);torch.set_num_threads(1)
    state={'id':args.output.name,'pid':os.getpid(),'status':'running','phase':'initializing','started_at':now(),
           'backend':args.backend,'device_id':args.device_id,'requested_episodes':args.episodes,'completed_episodes':0,
           'workers':min(args.workers,args.episodes),'seed_start':args.seed,'episode_seconds':args.seconds,
           'high_noise':args.high_noise,'pose_mode':args.pose_mode,'simulation_device':'cpu','paper_reproduced':False,
           'checkpoint_sha256':hashlib.sha256((args.checkpoint or HIGH_CHECKPOINT).read_bytes()).hexdigest(),
           'checkpoint_path':str((args.checkpoint or HIGH_CHECKPOINT).resolve()),
           'locomotion_checkpoint_sha256':hashlib.sha256(LOW_EXPORTED.read_bytes()).hexdigest(),'hardware':hardware,
           'source_sha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in [
               'decplm_mujoco/physx_reference_env.py','decplm_mujoco/physx_randomization.py','decplm_mujoco/evaluation_protocol.py',
               'decplm_mujoco/experiments/evaluate_physx_reference.py','decplm_mujoco/experiments/batch_physx_evaluation.py','decplm_mujoco/backend.py',
               'decplm_mujoco/env.py','decplm_mujoco/episode_contract.py','decplm_mujoco/convert_assets.py','decplm_mujoco/math_utils.py',
               'decplm_mujoco/policy.py','decplm_mujoco/paths.py','decplm_mujoco/experiments/audit_material_contract.py']},
           'scene_sha256':hashlib.sha256(args.scene.read_bytes()).hexdigest(),
           'material_contract':scene_material_contract(args.scene),
           'command':'U[-0.4,0.4]×3, U[0.1,0.3] 높이, 3–10초 resample, 0.1 dead zone, 5초 이동 대기',
           'domain_randomization':True,'initial_jitter':True,'collision_monitor_enabled':True,
           'metric_definition_verified':False,'no_successful_episode_filter':True}
    state['runtime_versions']={name:importlib.metadata.version(name) for name in ['torch','numpy','ovphysx','ovstage','mujoco']}
    if args.snapshot_manifest:
        manifest=json.loads(args.snapshot_manifest.read_text())
        for name,sha in state['source_sha256'].items():
            if manifest['files'][name]['sha256']!=sha:raise RuntimeError(f'코드 보존 SHA 불일치: {name}')
        if manifest['scene']['sha256']!=state['scene_sha256']:raise RuntimeError('장면 보존 SHA 불일치')
        state['runtime_snapshot']={'manifest':str(args.snapshot_manifest),'sha256':hashlib.sha256(args.snapshot_manifest.read_bytes()).hexdigest()}
    atomic_json(args.output/'batch.json',state)
    backend=None;children=[];connections=[];results=[];start=time.perf_counter();next_episode=0
    def interrupted(signum,frame):raise KeyboardInterrupt()
    signal.signal(signal.SIGINT,interrupted);signal.signal(signal.SIGTERM,interrupted)
    try:
        backend=Backend(args.backend,args.device_id)
        policy=backend.prepare(load_policy(args.checkpoint));lower=backend.prepare(load_locomotion())
        parameter_devices={name:str(p.device) for name,p in policy.actor.named_parameters()}
        capacity=state['workers']*2;state['inference_batch_capacity']=capacity
        state['inference_parameter_devices']=parameter_devices
        models={'actor':policy.actor,'lower':lower}
        def submit(connection):
            nonlocal next_episode
            if next_episode>=args.episodes:connection.send(None);return False
            i=next_episode;next_episode+=1
            params={'output':args.output/f'episode-{i:05d}','scene':args.scene,'backend':args.backend,'device_id':args.device_id,
                    'seed':args.seed+i,'seconds':args.seconds,'high_noise':args.high_noise,'pose_mode':args.pose_mode,
                    'domain_randomization':True,'initial_jitter':True,'monitor_collisions':True,'random_commands':True,
                    'no_low_noise':False,'no_render':True,'command':[0.,0.,0.,.2],'move_after':5.}
            connection.send({'episode':i,'args':params,'parameter_devices':parameter_devices});return True
        context=mp.get_context('spawn');active={}
        for i in range(state['workers']):
            parent,child=context.Pipe();process=context.Process(target=worker,args=(child,args.output/f'worker-{i}.log'))
            process.start();child.close();children.append(process);connections.append(parent)
            if submit(parent):active[parent]=process
        state['phase']='evaluating';atomic_json(args.output/'batch.json',state)
        while active:
            ready=wait(list(active),timeout=1.)
            if not ready:
                dead=[p for p in active.values() if not p.is_alive()]
                if dead:raise RuntimeError(f'평가 worker 종료: {[(p.pid,p.exitcode) for p in dead]}')
                continue
            # 짧은 수집 구간을 두어 다른 CPU 환경의 같은 시점 요청도 묶는다.
            remaining=[c for c in active if c not in ready]
            if remaining:ready+=wait(remaining,timeout=.002)
            predictions={'actor':[],'lower':[]}
            for connection in ready:
                message=connection.recv()
                if message['type']=='predict':predictions[message['kind']].append((connection,message['inputs']))
                elif message['type']=='error':raise RuntimeError(f'episode {message["episode"]}: {message["error"]}')
                elif message['type']=='done':
                    results.append(message['result'])
                    summary=aggregate_episodes(results,args.episodes);atomic_json(args.output/'summary.json',summary)
                    state.update(completed_episodes=len(results),wall_seconds=time.perf_counter()-start,summary=summary)
                    atomic_json(args.output/'batch.json',state)
                    if not submit(connection):del active[connection]
            for kind,pending in predictions.items():
                if not pending:continue
                width=52 if kind=='actor' else 45
                inputs=np.zeros((capacity,width),np.float32);offset=0;slices=[]
                for connection,value in pending:
                    count=len(value);inputs[offset:offset+count]=value;slices.append((connection,offset,count));offset+=count
                outputs=backend.predict(models[kind],torch.from_numpy(inputs)).numpy()
                statistics={**backend.statistics(),'statistics_scope':'공유 추론 서버 누적','inference_batch_capacity':capacity}
                if any(statistics['xla_cpu_fallback_counters'].values()):raise RuntimeError('NPU 추론 서버에서 CPU fallback 발생')
                for connection,offset,count in slices:connection.send({'ok':True,'outputs':outputs[offset:offset+count].copy(),'statistics':statistics})
        state.update(status='completed',phase='completed',backend_statistics=backend.statistics())
    except KeyboardInterrupt:
        state.update(status='stopped',phase='stopped')
    except BaseException:
        state.update(status='failed',phase='failed',error=traceback.format_exc());raise
    finally:
        for process in children:
            if state['status']=='completed':process.join(timeout=.2)
        for process in children:
            if process.is_alive():process.terminate()
        for process in children:
            process.join(timeout=5.)
            if process.is_alive():process.kill();process.join(timeout=2.)
        for connection in connections:connection.close()
        if backend is not None:backend.close()
        state.update(finished_at=now(),wall_seconds=time.perf_counter()-start)
        atomic_json(args.output/'batch.json',state)


if __name__=='__main__':main()
