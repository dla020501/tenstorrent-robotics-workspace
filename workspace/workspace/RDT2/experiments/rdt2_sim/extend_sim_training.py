"""Resume the actual300-step native checkpoint for700 updates at LR1e-5.

This extension keeps the dataset, frozen NPU caches and fixed validation cases.
It is a separate run: the original300-step report and task evaluation survive.
"""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'
os.environ.pop('TT_METAL_WATCHER',None)

import torch
import numpy as np
import ttnn
import ttml
import ttml.checkpointing as checkpointing
from tenstorrent.train_fm import NativeFMTrainer,sample_flow_inputs
from tenstorrent.shard_data import RobotShardStream
from tenstorrent.verify_fusion_device import device_handles
from experiments.rdt2_sim.train_sim_cached import stage_cache,validate,persist


def main():
    torch.set_num_threads(4)
    base=Path('/data/s2/minseok/rdt2-assets/evidence/three_hour_20261108');root=base/'sim_low_lr_extension';root.mkdir(exist_ok=True)
    parent=json.loads((base/'sim_training.json').read_text());assert parent['completed'] and parent['completed_steps']==300
    assert json.loads((base/'sim_checkpoint_cpu_audit.json').read_text())['passed']
    checkpoint=Path(parent['checkpoint']['path'])
    assert hashlib.file_digest(checkpoint.open('rb'),'sha256').hexdigest()==parent['checkpoint']['sha256']
    header=checkpointing.read_header(str(checkpoint))
    assert all(hashlib.file_digest(open(p,'rb'),'sha256').hexdigest()==h for p,h in header['source_sha256'].items())
    report={'completed':False,'scope':__doc__,'pid':os.getpid(),'stage':'opening PCI5','updates':[],
        'planned_updates':700,'resumed_from_step':300,'parent_checkpoint':parent['checkpoint'],
        'conditioner_backend':parent['conditioner_backend'],'evaluation_seeds':[11,29,47],
        'native_fm_active_tensors':250,'conditioner_frozen_tensors':729}
    persist(root,report);assert not device_handles()
    context=ttml.autograd.AutoContext.get_instance();context.open_device([1,1],[0])
    try:
        assert device_handles()==[5];device=context.get_device()
        trainer=NativeFMTrainer(batch_size=2,learning_rate=1e-4,total_steps=1000000,schedule='constant',warmup_steps=0,dtype=ttnn.float32)
        del trainer.conditioner
        assert all(v==header['run_config'][k] for k,v in trainer.run_config.items() if k!='seed')
        assert all(v==header['versions'][k] for k,v in trainer.versions.items())
        trainer.run_config=dict(header['run_config']);trainer.versions=dict(header['versions'])
        trainer.source_sha256=dict(header['source_sha256'])
        dataset=base/'sim_dataset'
        trainer.data=RobotShardStream(sorted((dataset/'train/shards').glob('*.tar')),dataset/'instructions.json',20261108)
        heldout=RobotShardStream(sorted((dataset/'heldout/shards').glob('*.tar')),dataset/'instructions.json',20261108)
        assert trainer.data.fingerprint==parent['train_dataset_fingerprint'] and heldout.fingerprint==parent['heldout_dataset_fingerprint']
        trainer.load(checkpoint)
        audit=json.loads((base/'sim_checkpoint_cpu_audit.json').read_text());fingerprints={}
        for group,node in {'model':trainer.expert.parameters,**trainer.optimizer.get_state_dict()}.items():
            if isinstance(node,ttml.NamedParameters):
                for name,value in node.items():
                    array=value.to_numpy(ttnn.float32,precision=ttml.autograd.PreferredPrecision.NATIVE)
                    fingerprints[group+':'+name]=hashlib.sha256(memoryview(np.ascontiguousarray(array).view(np.uint8))).hexdigest()
        assert fingerprints==audit['fingerprints'] and len(fingerprints)==1042
        report['fresh_native_loaded_all1042_model_optimizer_arrays_exact']=True
        trainer.source_sha256[str(Path(__file__))]=hashlib.file_digest(Path(__file__).open('rb'),'sha256').hexdigest()
        trainer.optimizer.set_lr(1e-5);trainer.run_config['learning_rate']=1e-5
        trainer.versions['parent_checkpoint_sha256']=parent['checkpoint']['sha256']
        caches={};cache_manifest={}
        for data in [trainer.data,heldout]:
            for index in range(len(data)):
                sample=data[index];key=sample['key'];path=base/'sim_native_conditioner_cache'/(key+'.pt')
                cache=torch.load(path,weights_only=True,map_location='cpu')
                assert cache['key']==key and torch.equal(cache['action'],torch.from_numpy(sample['action']))
                assert all(torch.isfinite(v).all() for pair in cache['kv'] for v in pair)
                caches[key]=cache;cache_manifest[key]=hashlib.file_digest(path.open('rb'),'sha256').hexdigest()
        report.update(source_sha256=trainer.source_sha256,run_config=trainer.run_config,cache_manifest_sha256=cache_manifest,
            train_samples=len(trainer.data),heldout_samples=len(heldout),frozen_conditioner_device_weights_released_after_cache=True)
        valid={key:caches[key] for _,key,_ in heldout.samples}
        validate(trainer,valid,report,root,'heldout_before')
        assert report['heldout_before']==parent['heldout_step300']
        report['fresh_native_validation24_exact_to_parent_step300']=True
        for update in range(700):
            report['stage']=f'low-LR native FM update {trainer.completed_steps+1}/1000';persist(root,report)
            begin=time.monotonic();trainer.accumulator.reset();indices=trainer.data.indices(2);losses=[];keys=[]
            for micro,index in enumerate(indices):
                context.reset_graph();trainer.optimizer.zero_grad();key=trainer.data.samples[index][1]
                state,target,pairs,mask=stage_cache(trainer,caches[key],device)
                noise,timestep=sample_flow_inputs(device,trainer.data.consumed+micro,20261108,ttnn.float32)
                loss=trainer.expert.loss(state,target,noise,timestep,pairs,mask)
                value=float(loss.to_numpy(ttnn.float32,precision=ttml.autograd.PreferredPrecision.NATIVE).reshape(-1)[0])
                loss.backward(False);assert all(p.is_grad_initialized() for p in trainer.parameters.values())
                trainer.accumulator.add();losses.append(value);keys.append(key);trainer.expert.trace.clear()
            trainer.accumulator.finish();norm=float(ttnn.to_torch(trainer.clip()).reshape(-1)[0]);trainer.optimizer.step()
            trainer.completed_steps+=1;trainer.data.commit(2);ttnn.synchronize_device(device)
            record={'step':trainer.completed_steps,'keys':keys,'loss':sum(losses)/2,'micro_losses':losses,
                'gradient_norm':norm,'seconds':time.monotonic()-begin,'learning_rate':trainer.optimizer.get_lr()}
            assert torch.isfinite(torch.tensor([record['loss'],norm])).all()
            report['updates'].append(record);persist(root,report);print(json.dumps(record),flush=True)
            if trainer.completed_steps in [350,400,500,700,1000]:validate(trainer,valid,report,root,f'heldout_step{trainer.completed_steps}')
        checkpoint=root/'fm_sim_step1000.checkpoint';trainer.save(checkpoint)
        with checkpoint.open('rb') as stream:os.fsync(stream.fileno())
        target=root/'fm_sim_step1000_weights.pt';temporary=target.with_suffix('.pt.tmp')
        with temporary.open('wb') as stream:torch.save(trainer.expert.export_checkpoint(),stream);stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,target);directory=os.open(root,os.O_RDONLY|os.O_DIRECTORY);os.fsync(directory);os.close(directory)
        report['checkpoint']={'path':str(checkpoint),'bytes':checkpoint.stat().st_size,'sha256':hashlib.file_digest(checkpoint.open('rb'),'sha256').hexdigest()}
        report['trained_weights']={'path':str(target),'bytes':target.stat().st_size,'sha256':hashlib.file_digest(target.open('rb'),'sha256').hexdigest()}
        report['completed_steps']=trainer.completed_steps;report['consumed_samples']=trainer.data.consumed
        report['all_declared_sources_unchanged']=all(hashlib.file_digest(open(p,'rb'),'sha256').hexdigest()==h for p,h in trainer.source_sha256.items())
        assert report['all_declared_sources_unchanged'];report.update(completed=True,stage='1000 cumulative native FM updates saved; task evaluation pending')
    finally:
        context.reset_graph();ttml.close_device_mesh();persist(root,report)


if __name__=='__main__':main()
