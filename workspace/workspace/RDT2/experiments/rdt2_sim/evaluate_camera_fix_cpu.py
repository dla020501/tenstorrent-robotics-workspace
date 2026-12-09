"""Controlled CPU repeat: only swap wrist-image order to the official contract.

Pretrained original CPU policy, same development seeds11/29/47 and noise,
same historical task/bridge/controller/success. No final holdout seeds reused.
"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
import subprocess
import time
from datetime import datetime,timezone
from pathlib import Path
import torch
from PIL import Image
from experiments.rdt2_sim.evaluate_cpu_policy import OriginalCPUPolicy


def main():
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/paper_cpu_20261108');result=root/'camera_order_fixed_cpu.json'
    assert not result.exists()
    baseline_path=root.parent/'three_hour_20261108/cpu_pretrained.json'
    baseline=json.loads(baseline_path.read_text());assert baseline['completed']
    paths=[Path(__file__),Path('experiments/rdt2_sim/paper_camera_worker.py'),Path('experiments/rdt2_sim/worker.py'),
        Path('experiments/rdt2_sim/bridge.py'),Path('experiments/rdt2_sim/evaluate_cpu_policy.py'),Path('utils.py'),
        Path('deploy/inference_real_fm.py'),Path('configs/robots/eval_bimanual_ur5e_config.yaml'),
        Path('models/rdt_runner.py'),*Path('models/rdt').glob('*.py')]
    report={'completed':False,'scope':__doc__,'cpu_process_npu_access_denied':True,'npu_executions':0,'training_updates':0,
        'registered_utc':datetime.now(timezone.utc).isoformat(),'seeds':[11,29,47],'episodes':[],'policy_queries':[],
        'original_camera_order':[0,1],'corrected_camera_order':[1,0],'action_arm_order_unchanged':[0,1],
        'baseline_sha256':hashlib.file_digest(baseline_path.open('rb'),'sha256').hexdigest(),
        'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths},
        'stage':'loading unchanged pretrained original CPU policy'}
    result.write_text(json.dumps(report,indent=2)+'\n');policy=OriginalCPUPolicy('pretrained')
    with (root/'camera_order_fixed_physics.log').open('w') as log:
        process=subprocess.Popen(['/workspace/workspace/.venv/bin/python','-m','experiments.rdt2_sim.paper_camera_worker'],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1)
        for seed in report['seeds']:
            process.stdin.write(json.dumps({'command':'reset','seed':seed,'label':'camera_order_fixed_cpu'})+'\n');process.stdin.flush()
            obs=json.loads(process.stdout.readline());query=0
            before=next(row for row in baseline['episodes'] if row['seed']==seed)
            assert before['initial_state_qpos']==obs['metrics']['initial_state_qpos']
            while not obs['done']:
                generator=torch.Generator().manual_seed(20261108+seed*1000+query)
                noise=torch.randn((1,24,20),generator=generator);begin=time.monotonic()
                actions=policy.predict(Image.open(obs['image']).convert('RGB'),obs['instruction'],noise)
                seconds=time.monotonic()-begin
                report['policy_queries'].append({'seed':seed,'query':query,'seconds':seconds,'image':obs['image']})
                process.stdin.write(json.dumps({'command':'chunk','actions':actions.tolist()})+'\n');process.stdin.flush()
                obs=json.loads(process.stdout.readline());query+=1
                report['stage']=f'camera order fixed CPU seed{seed} frame{obs["steps"]}/600'
                result.write_text(json.dumps(report,indent=2)+'\n')
                print(json.dumps({'seed':seed,'query':query,'seconds':seconds,'success':obs['metrics']['success']}),flush=True)
            report['episodes'].append(obs['metrics']);result.write_text(json.dumps(report,indent=2)+'\n')
        process.stdin.write(json.dumps({'command':'close'})+'\n');process.stdin.flush();process.stdin.close();assert process.wait()==0
    assert all(hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()==digest for p,digest in report['source_sha256'].items())
    report.update(completed=True,successes=sum(row['success'] for row in report['episodes']),
        stable_successes=sum(row['stable_success'] for row in report['episodes']),
        all_declared_sources_unchanged=True,stage='camera ordering CPU repeat complete')
    result.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report['episodes'],indent=2),flush=True)


if __name__=='__main__':main()
