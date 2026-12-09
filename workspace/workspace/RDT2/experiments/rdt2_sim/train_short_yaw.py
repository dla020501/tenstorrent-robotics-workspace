"""Native FM adaptation on stable short-yaw demonstrations with NPU feature caches.

The scripted MuJoCo demonstrations are explicit training labels. Frozen Qwen
features are computed on PCI5 and stored on host/NVMe, never computed on CPU.
Only the FM expert's original250 active tensors receive gradients and updates.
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
import ttnn
import ttml
from ttml.common.utils import no_grad
from rdt.dataset import collate_fn
from tenstorrent.train_fm import NativeFMTrainer,sample_flow_inputs
from tenstorrent.shard_data import RobotShardStream
from tenstorrent.checkpoint_layout import to_ttml_layout
from tenstorrent.verify_fusion_device import device_handles
from data.umi.pose_util import rot6d_to_mat_torch


def persist(root,report):
    p=root/'sim_training.json.tmp';p.write_text(json.dumps(report,indent=2)+'\n');os.replace(p,root/'sim_training.json')


def stage_cache(trainer,cache,device):
    pairs=[tuple(ttml.autograd.create_tensor(ttnn.from_torch(value,dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device),False)
                 for value in pair) for pair in cache['kv']]
    mask=ttml.autograd.Tensor.from_numpy(cache['mask'].numpy(),ttnn.TILE_LAYOUT,ttnn.float32);mask.set_requires_grad(False)
    state=ttml.autograd.Tensor.from_numpy(torch.zeros(1,1,1,20).numpy(),ttnn.TILE_LAYOUT,ttnn.float32);state.set_requires_grad(False)
    action=trainer.normalizer['action'].normalize(cache['action'].unsqueeze(0))
    target=ttml.autograd.Tensor.from_numpy(action.reshape(1,1,24,20).numpy(),ttnn.TILE_LAYOUT,ttnn.float32);target.set_requires_grad(False)
    return state,target,pairs,mask


def validate(trainer,caches,report,root,label):
    device=ttml.autograd.AutoContext.get_instance().get_device();records=[]
    with no_grad():
        for i,(key,cache) in enumerate(caches.items()):
            state,target,pairs,mask=stage_cache(trainer,cache,device)
            noise,timestep=sample_flow_inputs(device,200000+i,20261108,ttnn.float32)
            loss=trainer.expert.loss(state,target,noise,timestep,pairs,mask)
            value=float(loss.to_numpy(ttnn.float32,precision=ttml.autograd.PreferredPrecision.NATIVE).reshape(-1)[0])
            assert torch.isfinite(torch.tensor(value))
            prediction=trainer.expert.predict_action(state,noise,pairs,mask).get_value(ttml.autograd.PreferredPrecision.NATIVE)
            params=trainer.normalizer.params_dict['action']
            scale=ttnn.from_torch(params['scale'].detach().float().reshape(1,1,1,20),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
            offset=ttnn.from_torch(params['offset'].detach().float().reshape(1,1,1,20),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
            physical=ttnn.to_torch(ttnn.div(ttnn.subtract(prediction,offset),scale)).reshape(24,20)
            assert torch.isfinite(physical).all()
            truth=cache['action'];positions=[0,1,2,10,11,12]
            rotations=[]
            for start in [3,13]:
                actual=rot6d_to_mat_torch(physical[:,start:start+6]);expected=rot6d_to_mat_torch(truth[:,start:start+6])
                relative=actual@expected.transpose(-1,-2)
                angles=torch.acos(((relative.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2).clamp(-1,1))*180/torch.pi
                rotations.append(angles)
            records.append({'key':key,'flow_loss':value,'relative_position_rmse_m':float((physical[:,positions]-truth[:,positions]).square().mean().sqrt()),
                'gripper_width_mae_m':float((physical[:,[9,19]]-truth[:,[9,19]]).abs().mean()),
                'relative_rotation_mean_deg':float(torch.cat(rotations).mean())})
            trainer.expert.trace.clear()
    ttml.autograd.AutoContext.get_instance().reset_graph()
    report[label]=records;report[label+'_mean']=sum(r['flow_loss'] for r in records)/len(records);persist(root,report)


def main():
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/three_hour_20261108/short_yaw_run');dataset=root/'sim_dataset'
    collection=json.loads((dataset/'collection.json').read_text());assert collection['completed']
    assert all(not set(split['seeds'])&set(collection['evaluation_seeds_disjoint']) for split in collection['splits'].values())
    training=json.loads((root.parent/'training.json').read_text());assert training['passed']
    qualification=json.loads((root.parent/'frozen_attention_validation.json').read_text())
    assert qualification['passed'] and qualification['speedup']>1 and qualification['all_declared_sources_unchanged']
    assert all(hashlib.file_digest(open(n,'rb'),'sha256').hexdigest()==h for n,h in qualification['source_sha256'].items())
    report={'completed':False,'pid':os.getpid(),'scope':__doc__,'stage':'opening PCI5','updates':[],
        'training_labels':'privileged short-yaw scripted expert, stable-success demonstrations only; failures retained',
        'initialization':training['trained_weights'],'evaluation_seeds':[11,29,47],
        'train_seeds':collection['splits']['train']['seeds'],'validation_seeds':collection['splits']['heldout']['seeds'],
        'native_fm_active_tensors':250,'conditioner_frozen_tensors':729,'planned_updates':1000,
        'learned_conditioner_computation':'native PCI5 only; CPU cache storage and raw data collation',
        'conditioner_backend':'qualified frozen BF16 matrix-core projections and TTNN SDPA; FP32 expert unchanged',
        'attention_qualification_sha256':hashlib.file_digest((root.parent/'frozen_attention_validation.json').open('rb'),'sha256').hexdigest()}
    persist(root,report);assert not device_handles()
    context=ttml.autograd.AutoContext.get_instance();context.open_device([1,1],[0])
    try:
        assert device_handles()==[5];device=context.get_device()
        trainer=NativeFMTrainer(batch_size=2,learning_rate=1e-5,total_steps=1000000,schedule='constant',warmup_steps=0,dtype=ttnn.float32)
        from experiments.rdt2_sim.frozen_attention import MatrixCoreAttentionVision,MatrixCoreAttentionLanguage
        trainer.conditioner.vision.__class__=MatrixCoreAttentionVision
        trainer.conditioner.language.__class__=MatrixCoreAttentionLanguage
        weights=torch.load(training['trained_weights']['path'],weights_only=True,mmap=True,map_location='cpu')
        config=trainer.expert.config;head_dim=config['rdt']['hidden_size']//config['rdt']['num_heads']
        for name,p in trainer.expert.parameters.items():
            value=to_ttml_layout(name,weights[name].float(),config['rdt']['num_kv_heads'],head_dim)
            p.set_value(ttnn.from_torch(value,dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device))
        del weights
        trainer.optimizer=ttml.optimizers.AdamWFullPrecision(trainer.parameters,
            ttml.optimizers.AdamWFullPrecisionConfig.make(lr=1e-5,beta1=.9,beta2=.999,epsilon=1e-8,weight_decay=.01))
        instructions=dataset/'instructions.json'
        trainer.data=RobotShardStream(sorted((dataset/'train/shards').glob('*.tar')),instructions,20261108)
        heldout=RobotShardStream(sorted((dataset/'heldout/shards').glob('*.tar')),instructions,20261108)
        trainer.run_config.update(seed=20261108,dataset='stable short-yaw TwoArmLift demonstrations',frozen_conditioner_cache=True)
        trainer.versions['sim_demonstration_manifest_sha256']=hashlib.file_digest((dataset/'collection.json').open('rb'),'sha256').hexdigest()
        trainer.versions['initial_fm_export']=training['trained_weights']
        trainer.versions['frozen_conditioner_qualification_sha256']=report['attention_qualification_sha256']
        trainer.source_sha256.update({str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in
            [*[Path('experiments/rdt2_sim')/name for name in ['train_short_yaw.py','bridge.py','worker.py','collect_short_yaw_demonstrations.py','short_yaw_worker.py','frozen_matrix_core.py','frozen_attention.py']],
             Path('data/umi/pose_util.py'),Path('/workspace/state/rdt2/metal-build/tt-train/sources/ttml/_ttml.abi3.so'),
             Path('/workspace/state/rdt2/metal-build/ttnn/_ttnncpp.so')]})
        report.update(source_sha256=trainer.source_sha256,run_config=trainer.run_config,train_dataset_fingerprint=trainer.data.fingerprint,
            heldout_dataset_fingerprint=heldout.fingerprint,train_samples=len(trainer.data),heldout_samples=len(heldout))
        caches={};cache_root=root/'sim_native_conditioner_cache';cache_root.mkdir(exist_ok=True)
        total=len(trainer.data)+len(heldout)
        with no_grad():
            for data in [trainer.data,heldout]:
                for index in range(len(data)):
                    context.reset_graph();sample=data[index];key=sample['key']
                    report['stage']=f'computing native frozen Qwen cache {len(caches)+1}/{total}';persist(root,report)
                    batch=collate_fn([sample],trainer.processor,data.instructions,image_corruption=False,state_dim=20)
                    raw=dict(batch['vision_language_model_inputs']);begin=time.monotonic()
                    _,kv,_,length=trainer.conditioner.forward(raw,return_cache=True)
                    pairs=[tuple(ttnn.to_torch(ttnn.typecast(v.get_value(ttml.autograd.PreferredPrecision.NATIVE),ttnn.float32)) for v in kv[layer]) for layer in trainer.expert.config['selected_layers']]
                    padded=pairs[0][0].shape[-2]
                    mask=torch.nn.functional.pad(raw['attention_mask'].float(),(0,padded-length)).reshape(1,1,1,padded).expand(1,1,32,padded).contiguous()
                    cache={'kv':pairs,'mask':mask,'action':torch.from_numpy(sample['action']),'key':key,'native_conditioner_seconds':time.monotonic()-begin}
                    torch.save(cache,cache_root/(key+'.pt'));caches[key]=cache
                    trainer.conditioner.vision.trace.clear();trainer.conditioner.language.trace.clear()
        context.reset_graph()
        # The frozen model has finished all learned feature computation. Keep
        # only its NPU-generated cache; its weights compete with AdamW/adjoints.
        del trainer.conditioner
        ttnn.synchronize_device(device)
        report['frozen_conditioner_device_weights_released_after_cache']=True
        valid={key:caches[key] for _,key,_ in heldout.samples}
        report['cache_generation_completed']=True;report['stage']='fixed simulated heldout loss before adaptation';persist(root,report)
        validate(trainer,valid,report,root,'heldout_before')
        for update in range(1000):
            report['stage']=f'actual simulated-task native FM update {update+1}/1000';persist(root,report)
            begin=time.monotonic();trainer.accumulator.reset();indices=trainer.data.indices(2);losses=[];keys=[]
            for micro,index in enumerate(indices):
                context.reset_graph();trainer.optimizer.zero_grad();key=trainer.data.samples[index][1]
                state,target,pairs,mask=stage_cache(trainer,caches[key],device)
                noise,timestep=sample_flow_inputs(device,trainer.data.consumed+micro,20261108,ttnn.float32)
                loss=trainer.expert.loss(state,target,noise,timestep,pairs,mask)
                value=float(loss.to_numpy(ttnn.float32,precision=ttml.autograd.PreferredPrecision.NATIVE).reshape(-1)[0])
                loss.backward(False)
                assert all(p.is_grad_initialized() for p in trainer.parameters.values())
                trainer.accumulator.add();losses.append(value);keys.append(key)
                trainer.expert.trace.clear()
            trainer.accumulator.finish();norm=float(ttnn.to_torch(trainer.clip()).reshape(-1)[0]);trainer.optimizer.step()
            trainer.completed_steps+=1;trainer.data.commit(2);ttnn.synchronize_device(device)
            record={'step':update+1,'keys':keys,'loss':sum(losses)/2,'micro_losses':losses,'gradient_norm':norm,
                'seconds':time.monotonic()-begin,'learning_rate':trainer.optimizer.get_lr()}
            assert torch.isfinite(torch.tensor([record['loss'],norm])).all()
            report['updates'].append(record);persist(root,report);print(json.dumps(record),flush=True)
            if update+1 in [25,100,300,500,1000]:validate(trainer,valid,report,root,f'heldout_step{update+1}')
            if update+1 in [100,300,500]:
                target=root/f'fm_sim_step{update+1}_weights.pt';temporary=target.with_suffix('.pt.tmp')
                with temporary.open('wb') as stream:
                    torch.save(trainer.expert.export_checkpoint(),stream);stream.flush();os.fsync(stream.fileno())
                os.replace(temporary,target)
                directory=os.open(root,os.O_RDONLY|os.O_DIRECTORY);os.fsync(directory);os.close(directory)
                report.setdefault('intermediate_exports',[]).append({'step':update+1,'path':str(target),
                    'sha256':hashlib.file_digest(target.open('rb'),'sha256').hexdigest(),'bytes':target.stat().st_size})
                persist(root,report)
        report['stage']='saving native simulated-task optimizer/model checkpoint';persist(root,report)
        checkpoint=root/'fm_sim_step1000.checkpoint';trainer.save(checkpoint)
        with checkpoint.open('rb') as stream:os.fsync(stream.fileno())
        weights=trainer.expert.export_checkpoint();target=root/'fm_sim_step1000_weights.pt';temporary=target.with_suffix('.pt.tmp')
        with temporary.open('wb') as stream:torch.save(weights,stream);stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,target);directory=os.open(root,os.O_RDONLY|os.O_DIRECTORY);os.fsync(directory);os.close(directory)
        report['trained_weights']={'path':str(target),'sha256':hashlib.file_digest(target.open('rb'),'sha256').hexdigest(),'bytes':target.stat().st_size}
        report['checkpoint']={'path':str(checkpoint),'sha256':hashlib.file_digest(checkpoint.open('rb'),'sha256').hexdigest(),
            'bytes':checkpoint.stat().st_size,'file_and_directory_fsynced':True}
        report['completed_steps']=trainer.completed_steps;report['consumed_samples']=trainer.data.consumed
        report['all_declared_sources_unchanged']=all(hashlib.file_digest(open(n,'rb'),'sha256').hexdigest()==h for n,h in trainer.source_sha256.items())
        assert report['all_declared_sources_unchanged'];report.update(completed=True,stage='1000 actual short-yaw simulated-task FM updates complete; closed-loop evaluation pending')
    finally:
        context.reset_graph();ttml.close_device_mesh();persist(root,report)
    print(json.dumps({k:v for k,v in report.items() if k!='source_sha256'},indent=2),flush=True)


if __name__=='__main__':main()
