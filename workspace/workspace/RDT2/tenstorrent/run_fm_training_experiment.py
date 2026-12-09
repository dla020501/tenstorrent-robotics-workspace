"""Actual FP32 FM fine-tuning on real UR5e shards and fixed held-out samples."""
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
from tenstorrent.verify_fusion_device import device_handles


def persist(root,report):
    temporary=root/'training.json.tmp'
    temporary.write_text(json.dumps(report,indent=2)+'\n');os.replace(temporary,root/'training.json')


def evaluate(trainer,indices,report,root,label):
    context=ttml.autograd.AutoContext.get_instance();device=context.get_device();rows=[]
    with no_grad():
        for i,index in enumerate(indices):
            context.reset_graph();sample=trainer.data[index]
            batch=collate_fn([sample],trainer.processor,trainer.data.instructions,image_corruption=False,state_dim=20)
            raw=dict(batch['vision_language_model_inputs'])
            actions=trainer.normalizer['action'].normalize(batch['actions'])
            state=ttml.autograd.Tensor.from_numpy(batch['states'].float().reshape(1,1,1,20).numpy(),ttnn.TILE_LAYOUT,ttnn.float32)
            target=ttml.autograd.Tensor.from_numpy(actions.float().reshape(1,1,24,20).numpy(),ttnn.TILE_LAYOUT,ttnn.float32)
            noise,timestep=sample_flow_inputs(device,100000+i,trainer.run_config['seed'],ttnn.float32)
            _,cache,_,length=trainer.conditioner.forward(raw,return_cache=True)
            selected=[tuple(ttml.autograd.create_tensor(ttnn.typecast(v.get_value(ttml.autograd.PreferredPrecision.NATIVE),ttnn.float32),False)
                for v in cache[layer]) for layer in trainer.expert.config['selected_layers']]
            padded=selected[0][0].get_value(ttml.autograd.PreferredPrecision.NATIVE).shape[-2]
            mask=torch.nn.functional.pad(raw['attention_mask'].float(),(0,padded-length)).reshape(1,1,1,padded).expand(1,1,32,padded).contiguous()
            mask=ttml.autograd.Tensor.from_numpy(mask.numpy(),ttnn.TILE_LAYOUT,ttnn.float32)
            loss=trainer.expert.loss(state,target,noise,timestep,selected,mask)
            scalar=float(loss.to_numpy(ttnn.float32,precision=ttml.autograd.PreferredPrecision.NATIVE).reshape(-1)[0])
            assert torch.isfinite(torch.tensor(scalar))
            rows.append({'key':sample['key'],'sample_index':index,'flow_matching_loss':scalar,'flow_ordinal':100000+i})
            trainer.conditioner.vision.trace.clear();trainer.conditioner.language.trace.clear();trainer.expert.trace.clear()
            report[label]=rows;persist(root,report)
    context.reset_graph();return rows


def main():
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/three_hour_20261108');root.mkdir(exist_ok=True)
    report={'passed':False,'scope':__doc__,'pid':os.getpid(),'stage':'opening PCI5',
        'train_updates_planned':20,'steps':[],'batch_size':2,'training_data':'real bimanual UR5e shards; not simulated lift demonstrations',
        'sim_task_success_claimed':False,'watcher_enabled':False,'training_seconds':[]}
    persist(root,report);assert not device_handles()
    context=ttml.autograd.AutoContext.get_instance();context.open_device([1,1],[0])
    try:
        assert device_handles()==[5]
        report['stage']='loading original production FM trainer';persist(root,report)
        trainer=NativeFMTrainer(batch_size=2,learning_rate=1e-4,total_steps=1000000,schedule='constant',warmup_steps=0,dtype=ttnn.float32)
        sources=dict(trainer.source_sha256)
        # Freeze transitive native sources as well as the trainer's manifest.
        for p in [Path(__file__),*Path('tenstorrent').glob('*.py'),*Path('tenstorrent/kernels').rglob('*.cpp'),*Path('tenstorrent/kernels').rglob('*.hpp')]:
            sources[str(p)]=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
        report.update(source_sha256=sources,run_config=trainer.run_config,dataset_fingerprint=trainer.data.fingerprint)
        trainer.data.indices(2);holdout=trainer.data.order[-2:]
        assert not set(holdout)&set(trainer.data.order[:40])
        report['heldout_indices']=holdout;report['stage']='fixed held-out loss before training';persist(root,report)
        evaluate(trainer,holdout,report,root,'heldout_before')
        before=trainer.expert.parameters['state_adaptor.0.bias'].get_value(ttml.autograd.PreferredPrecision.NATIVE)
        initial=ttnn.to_torch(before).clone()
        for _ in range(20):
            report['stage']=f'actual native update {trainer.completed_steps+1}/20';persist(root,report)
            ttnn.synchronize_device(context.get_device());start=time.monotonic();record=trainer.step()
            ttnn.synchronize_device(context.get_device());report['training_seconds'].append(time.monotonic()-start)
            report['steps'].append(record);persist(root,report);print(json.dumps(record),flush=True)
        report['stage']='fixed held-out loss after training';persist(root,report)
        evaluate(trainer,holdout,report,root,'heldout_after')
        updated=ttnn.to_torch(trainer.expert.parameters['state_adaptor.0.bias'].get_value(ttml.autograd.PreferredPrecision.NATIVE))
        report['example_parameter_max_abs_change']=float((updated-initial).abs().max());assert not torch.equal(initial,updated)
        report['stage']='saving actual trained checkpoint';persist(root,report)
        trainer.save(root/'fm_step20.checkpoint')
        report['checkpoint_bytes']=(root/'fm_step20.checkpoint').stat().st_size
        report['stage']='exporting original-layout trained FM weights';persist(root,report)
        weights=trainer.expert.export_checkpoint();assert len(weights)==292
        temporary=root/'fm_step20_weights.pt.tmp';target=root/'fm_step20_weights.pt'
        with temporary.open('wb') as stream:torch.save(weights,stream);stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,target);directory=os.open(root,os.O_RDONLY|os.O_DIRECTORY);os.fsync(directory);os.close(directory)
        report['trained_weights']={'path':str(target),'bytes':target.stat().st_size,'sha256':hashlib.file_digest(target.open('rb'),'sha256').hexdigest()}
        report['dataset_state']=trainer.data.state_dict()
        report['source_hashes_unchanged']=all(hashlib.file_digest(open(n,'rb'),'sha256').hexdigest()==h for n,h in sources.items())
        assert report['source_hashes_unchanged'];report.update(passed=True,stage='20 actual updates and heldout comparison complete')
    finally:
        context.reset_graph();ttml.close_device_mesh();persist(root,report)
    print(json.dumps({k:v for k,v in report.items() if k!='source_sha256'},indent=2),flush=True)


if __name__=='__main__':main()
