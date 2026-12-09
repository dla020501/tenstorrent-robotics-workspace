"""Matched CPU250-vs-NPU250 policy evaluation with native mixed precision.

Qwen and FM inference, sampling and unnormalization run on PCI5. Physics,
preprocessing and metrics run on host. Public initialization and CPU250/native
inference are repeated on seed53 to separate training gains and backend failure.
NPU250 then uses all three development and five previously registered final
seeds, without success-based stopping or checkpoint selection.
"""
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'
os.environ.pop('TT_METAL_WATCHER',None)

import torch
import ttnn
import ttml
from PIL import Image
from ttml.common.utils import no_grad
from tenstorrent.autocast_fm import AutocastFMExpert
from tenstorrent.fm_policy import NativeFMPolicy
from tenstorrent.verify_fusion_device import device_handles
from experiments.audit_native_reactive_autocast import stage_record


def main():
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/matched_reactive_training_20261116')
    prior=root.parent/'cpu_reactive_teacher_20261108'
    training=json.loads((root/'training.json').read_text());assert training['completed'] and training['actual_optimizer_updates']==250
    result=root/'native_rollouts.json';assert not result.exists()
    registered=json.loads((root/'evaluation_registration.json').read_text())
    inputs=torch.load(root/'evaluation_inputs.pt',weights_only=True)
    historical=json.loads((prior/'cpu_trained_rollouts.json').read_text())
    report={'scope':__doc__,'completed':False,'stage':'opening PCI5','episodes':[],'queries':[],'heldout':{},
        'actual_native_training_updates':250,'trained_conditioner':'frozen CPU feature cache shared with successful CPU training',
        'inference_conditioner':'repaired default native Qwen; no CPU learned operations',
        'training_gradient_qualification':'strict1e-3 gate still failed; this is a diagnostic rollout',
        'primary_seed':registered['primary_seed'],'weights':{},'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
            for p in [Path(__file__),Path('tenstorrent/autocast_fm.py'),Path('tenstorrent/fm_policy.py'),
                Path('tenstorrent/vision_fp32.py'),Path('tenstorrent/ttml_qwen_vision.py'),Path('experiments/rdt2_sim/paper_camera_worker.py')]}}
    result.write_text(json.dumps(report,indent=2)+'\n')
    assert not device_handles();context=ttml.autograd.AutoContext.get_instance();context.open_device([1,1],[0]);assert device_handles()==[5]
    device=context.get_device()
    config=json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    records=torch.load(prior/'corrected_cpu_features.pt',weights_only=True,mmap=True)['heldout']
    public=Path(Path('outputs/tenstorrent/checkpoint/weights_path.txt').read_text().strip())
    for label,path in [('public0',public),('cpu250',prior/'weights_step_000250.pt'),('npu250',root/'native_step000250_weights.pt')]:
        weights=torch.load(path,weights_only=True,mmap=True,map_location='cpu')
        report['weights'][label]={'path':str(path),'sha256':hashlib.file_digest(path.open('rb'),'sha256').hexdigest(),
            'CPU_training_updates':250 if label=='cpu250' else 0,'NPU_training_updates':250 if label=='npu250' else 0}
        model=AutocastFMExpert(config,weights)
        for p in model.parameters.values():p.set_requires_grad(False)
        losses=[];errors=[]
        for index,record in enumerate(records):
            context.reset_graph()
            given=inputs['heldout'][index]
            state,target,noise,timestep,cache,mask=stage_record(record,given['flow_noise'],given['timestep'],device)
            with no_grad():
                loss=model.loss(state,target,noise,timestep,cache,mask)
                sample=ttml.autograd.Tensor.from_numpy(given['sampling_noise'].reshape(1,1,24,20).numpy(),ttnn.TILE_LAYOUT,ttnn.float32)
                sample.set_requires_grad(False)
                output=model.predict_action(state,sample,cache,mask)
            normalized=torch.from_numpy(output.to_numpy(ttnn.float32,precision=ttml.autograd.PreferredPrecision.NATIVE)).reshape(1,24,20)
            losses.append(float(loss.to_numpy(ttnn.float32,precision=ttml.autograd.PreferredPrecision.NATIVE).reshape(-1)[0]))
            errors.append(float(torch.nn.functional.mse_loss(normalized,record['normalized'])))
            report['stage']=f'{label} native expert, fixed CPU feature heldout {index+1}/70'
            result.write_text(json.dumps(report,indent=2)+'\n')
        report['heldout'][label]={'feature_source':'identical CPU Qwen cache','flow_loss':sum(losses)/70,
            'normalized_action_mse':sum(errors)/70,'all70_errors':errors}
        context.reset_graph();del model
    del records
    initial=torch.load(prior/'weights_step_000250.pt',weights_only=True,mmap=True)
    policy=NativeFMPolicy(device,weights=initial)
    with (root/'native_rollouts_physics.log').open('w') as log:
        physics=subprocess.Popen(['/workspace/workspace/.venv/bin/python','-m','experiments.rdt2_sim.paper_camera_worker'],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1)
        for label,path,seeds in [('npu250',root/'native_step000250_weights.pt',[53]),
                                 ('cpu250',prior/'weights_step_000250.pt',[53]),('public0',public,[53]),
                                 ('npu250',root/'native_step000250_weights.pt',[41,67,1201,1213,1217,1223,1229])]:
            context.reset_graph()
            policy.expert=AutocastFMExpert(config,torch.load(path,weights_only=True,mmap=True,map_location='cpu'))
            for p in policy.expert.parameters.values():p.set_requires_grad(False)
            for seed in seeds:
                physics.stdin.write(json.dumps({'command':'reset','seed':seed,'label':f'matched_{label}_native_autocast_seed{seed}_20261116'})+'\n');physics.stdin.flush()
                obs=json.loads(physics.stdout.readline());query=0
                old=next(row for row in historical['episodes'] if row['seed']==seed)
                initial_hash=hashlib.file_digest(Path(obs['image']).open('rb'),'sha256').hexdigest()
                assert obs['metrics']['initial_state_qpos']==old['initial_state_qpos']
                assert initial_hash==hashlib.file_digest((Path(old['video']).parent/'observation_000.jpg').open('rb'),'sha256').hexdigest()
                while not obs['done']:
                    begin=time.monotonic()
                    output=policy.predict(Image.open(obs['image']).convert('RGB'),obs['instruction'],torch.zeros(20),inputs['rollout_noise'][str(seed)][query])
                    actions=ttnn.to_torch(output['actions']).reshape(24,20).float();assert torch.isfinite(actions).all()
                    report['queries'].append({'arm':label,'seed':seed,'query':query,'seconds':time.monotonic()-begin})
                    physics.stdin.write(json.dumps({'command':'chunk','actions':actions.tolist()})+'\n');physics.stdin.flush()
                    obs=json.loads(physics.stdout.readline());query+=1;context.reset_graph()
                    report['stage']=f'{label} native mixed inference seed{seed} frame{obs["steps"]}/600'
                    result.write_text(json.dumps(report,indent=2)+'\n');print(report['stage'],flush=True)
                report['episodes'].append(dict(obs['metrics'],arm=label,initial_image_sha256=initial_hash,
                    CPU_training_updates=250 if label=='cpu250' else 0,NPU_training_updates=250 if label=='npu250' else 0,
                    same_initial_qpos_and_JPEG_as_historical_CPU=True,queries=query,
                    historical_cpu_success=old['stable_success'],historical_cpu_max_lift_m=old['max_lift_m'],
                    video=str(Path(obs['image']).parent/'rollout.mp4')))
                result.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report['episodes'][-1]),flush=True)
        physics.stdin.write(json.dumps({'command':'close'})+'\n');physics.stdin.flush();physics.stdin.close();assert physics.wait()==0
    assert all(hashlib.file_digest(Path(path).open('rb'),'sha256').hexdigest()==digest for path,digest in report['source_sha256'].items())
    context.reset_graph();ttml.close_device_mesh()
    report.update(completed=True,stage='Matched training-control and native rollout evaluation complete',all_declared_sources_unchanged=True)
    result.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
