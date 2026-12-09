"""Observe the pinned official CPU trainer and publish identical NPU inputs.

The official WebDataset, augmentation, batch64, random initialization, loss,
DeepSpeed ZeRO1 optimizer and schedule stay in the upstream trainer. A bounded
three-batch queue synchronizes the slower native backend. Consumed input cache
is disposable after both updates; first two batches and all summaries remain.
"""
import hashlib
import json
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
import torch


def first_gradient(gradient,name,trace):
    if trace['step']==0:trace['first_gradients'][name]=gradient.detach().clone()
    return gradient


def frozen_recipe_cache(model,raw,selected_layers):
    """Segment the frozen backbone; keep the actual trainable FM batch64."""
    parts=[[[],[]] for _ in selected_layers];offset=0;begin=time.monotonic()
    root=Path('/data/s2/minseok/rdt2-assets/evidence/official_recipe_20261116')
    for sample in range(raw['input_ids'].shape[0]):
        grid=raw['image_grid_thw'][sample:sample+1];count=int(grid.prod())
        single={'input_ids':raw['input_ids'][sample:sample+1],
            'attention_mask':raw['attention_mask'][sample:sample+1],
            'image_grid_thw':grid,'pixel_values':raw['pixel_values'][offset:offset+count]}
        outputs=model(**single,use_cache=True);offset+=count
        for result,layer in zip(parts,selected_layers):
            for destination,value in zip(result,outputs.past_key_values[layer]):destination.append(value)
        del outputs
        progress={'completed':sample+1==raw['input_ids'].shape[0],'processed_images':sample+1,
            'batch_size':int(raw['input_ids'].shape[0]),'seconds':time.monotonic()-begin}
        tmp=root/'cpu_features.tmp';tmp.write_text(json.dumps(progress)+'\n');tmp.rename(root/'cpu_features.json')
    assert offset==raw['pixel_values'].shape[0]
    return [tuple(torch.cat(values,dim=0) for values in pair) for pair in parts]


def initialize_recipe_trace(accelerator,model,config):
    root=Path('/data/s2/minseok/rdt2-assets/evidence/official_recipe_20261116')
    assert str(accelerator.distributed_type)=='DistributedType.DEEPSPEED'
    assert accelerator.device.type=='cpu' and accelerator.num_processes==1
    (root/'inputs').mkdir(exist_ok=True)
    module=accelerator.unwrap_model(model)
    state={name:value.detach().cpu().clone() for name,value in module.state_dict().items()}
    assert len(state)==292 and all(value.dtype==torch.bfloat16 for value in state.values())
    assert not (root/'initial_weights.pt').exists()
    torch.save(state,root/'initial_weights.pt')
    expert=dict(config['model'],state_dim=config['common']['state_dim'],action_dim=config['common']['action_dim'],pred_horizon=config['common']['action_chunk_size'])
    (root/'expert_config.json').write_text(json.dumps(expert,indent=2)+'\n')
    upstream=root/'upstream_cpu'
    paths=[upstream/'rdt/train.py',upstream/'rdt/sample.py',upstream/'rdt/dataset.py',upstream/'data/image_corrupt.py',Path(__file__),
           *sorted((upstream/'models/rdt').glob('*.py')),upstream/'models/rdt_runner.py']
    source={str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths}
    trace={'root':root,'step':0,'first_gradients':{},'source_sha256':source,'initialization_sha256':hashlib.file_digest((root/'initial_weights.pt').open('rb'),'sha256').hexdigest()}
    trace['hooks']=[p.register_hook(partial(first_gradient,name=name,trace=trace)) for name,p in module.named_parameters()]
    report={'completed':False,'stage':'official trainer initialized','actual_optimizer_updates':0,'target_updates':1000000,
        'effective_batch':64,'CPU_process_NPU_access_denied':True,'DeepSpeed_Zero_stage':1,
        'training_model_dtype':'BF16','learning_rate':1e-4,'scheduler':'constant','image_augmentation':True,
        'source_sha256':source,'initialization_sha256':trace['initialization_sha256'],'started_utc':datetime.now(timezone.utc).isoformat()}
    (root/'cpu_registration.json').write_text(json.dumps(report,indent=2)+'\n')
    (root/'cpu_progress.json').write_text(json.dumps(report,indent=2)+'\n')
    return trace


def publish_recipe_batch(trace,step,batch,target,cache,model):
    root=trace['root'];trace['step']=step
    while True:
        native=root/'native_progress.json'
        done=json.loads(native.read_text())['actual_optimizer_updates'] if native.exists() else 0
        if step-done<3:break
        assert not (root/'native_failure.json').exists()
        time.sleep(2)
    trace['begin']=time.monotonic()
    assert all(hashlib.file_digest(Path(name).open('rb'),'sha256').hexdigest()==digest for name,digest in trace['source_sha256'].items())
    rng=torch.get_rng_state()
    noise=torch.randn(target.shape,dtype=target.dtype,device='cpu')
    times=model.module.sample_timesteps(target.shape[0],torch.device('cpu'))
    trace['expected_rng_after_flow']=torch.get_rng_state()
    torch.set_rng_state(rng)
    data={'step':step+1,'raw':dict(batch['vision_language_model_inputs']),'states':batch['states'].to(torch.bfloat16),
          'target':target,'noise':noise,'times':times,'CPU_rng_before_flow':rng}
    if step==0:data['cpu_diagnostic_first_sample_cache']=[tuple(v[:1].detach().clone() for v in pair) for pair in cache]
    path=root/'inputs'/f'batch_{step+1:09d}.pt'
    tmp=path.with_suffix('.tmp');torch.save(data,tmp);tmp.rename(path)
    summary={'step':step+1,'batch':int(target.shape[0]),'image_augmentation':True,
        'input_sha256':hashlib.file_digest(path.open('rb'),'sha256').hexdigest(),'queue_file':str(path)}
    with (root/'input_batches.jsonl').open('a') as stream:stream.write(json.dumps(summary)+'\n')


def record_recipe_update(trace,step,loss,model):
    root=trace['root'];assert step==trace['step']+1 and model.global_steps==step
    norm=model.get_global_grad_norm();norm=float(norm) if norm is not None else None
    row={'step':step,'flow_loss':float(loss.detach()),'gradient_norm':norm,'learning_rate':float(model.get_lr()[0]),
         'frozen_Qwen_seconds':json.loads((root/'cpu_features.json').read_text())['seconds'],
         'optimizer_step_seconds_excluding_Qwen_and_queue':time.monotonic()-trace['begin'],
         'DeepSpeed_optimizer_class':type(model.optimizer).__name__}
    if step==1:
        torch.save(trace['first_gradients'],root/'cpu_first_gradients.pt')
        row['active_gradient_parameters']=len(trace['first_gradients'])
        (root/'active_parameter_names.json').write_text(json.dumps(sorted(trace['first_gradients']),indent=2)+'\n')
        for handle in trace['hooks']:handle.remove()
        trace['first_gradients'].clear()
    if step in (1,2):
        torch.save({name:value.detach().cpu().clone() for name,value in model.module.state_dict().items()},root/f'cpu_weights_step{step:09d}.pt')
        torch.save(model.optimizer.state_dict(),root/f'cpu_optimizer_step{step:09d}.pt')
    with (root/'cpu_updates.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
    report={'completed':step==1000000,'stage':f'official CPU DeepSpeed update {step}/1000000',
            'actual_optimizer_updates':step,'last_update':row,'all_declared_sources_unchanged':True,
            'updated_utc':datetime.now(timezone.utc).isoformat()}
    tmp=root/'cpu_progress.tmp';tmp.write_text(json.dumps(report,indent=2)+'\n');tmp.rename(root/'cpu_progress.json')
    print('OFFICIAL_CPU_UPDATE '+json.dumps(row),flush=True)
