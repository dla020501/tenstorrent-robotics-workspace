"""Run the pinned official recipe with matched BF16 rotary metadata.

The unchanged upstream dataset and image augmentation run once on the host.
Both backends receive identical actual batch64 inputs/noise/times. Native
Qwen features are freshly recomputed here; CPU diagnostic caches are never
used by this training loop. BF16 gradients are reduced before FP32-master
AdamW. Sequential sample reduction differs from CPU's batched kernels.
"""
import os
os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'
os.environ.pop('TT_METAL_WATCHER',None)

import gc
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
import torch
import ttnn
import ttml
import ttml.checkpointing as checkpointing
from safetensors import safe_open
from transformers import Qwen2_5_VLConfig
from ttml.common.utils import no_grad
from tenstorrent.official_recipe_fm import OfficialRecipeFMExpert, OfficialBF16MSE
from tenstorrent.ttml_qwen_conditioner import TTMLQwenConditioner
from tenstorrent.official_recipe_conditioner import OfficialRecipeQwenConditioner
from tenstorrent.verify_fusion_device import device_handles
from tenstorrent.gradient_accum import Fp32GradientAccumulator
from tenstorrent.clip_grad import Fp32ClipGradNorm
from tenstorrent.checkpoint_layout import from_ttml_layout


class Batch64Loss(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,loss):return ttnn.multiply(loss.get_value(ttml.autograd.PreferredPrecision.NATIVE),1/64)

    @staticmethod
    def backward(ctx,gradient):return ttnn.multiply(gradient,1/64)


def verify_loss_contract(root,context):
    data=torch.load(root/'BF16_loss_contract.pt',weights_only=True)
    rows=[]
    for index in [0,17,63]:
        context.reset_graph()
        prediction,target=[ttml.autograd.Tensor.from_numpy(data[key][index].float().reshape(1,1,24,20).numpy(),ttnn.TILE_LAYOUT,ttnn.bfloat16) for key in ['prediction','target']]
        prediction.set_requires_grad(True);target.set_requires_grad(False)
        loss=OfficialBF16MSE.apply(prediction,target)
        value=float(loss.to_numpy(ttnn.float32,precision=ttml.autograd.PreferredPrecision.NATIVE).reshape(-1)[0])
        Batch64Loss.apply(loss).backward(False)
        actual=ttnn.to_torch(prediction.get_grad()).reshape(24,20).float()
        expected=data['gradient'][index].float()
        row={'sample':index,'gradient_bitwise_equal':torch.equal(actual,expected),
             'forward_abs_error':abs(value-float(data['sample_loss_FP32'][index]))}
        rows.append(row);assert row['gradient_bitwise_equal'] and row['forward_abs_error']<1e-5,row
    context.reset_graph()
    (root/'native_BF16_loss_contract.json').write_text(json.dumps({'passed':True,'cases':rows},indent=2)+'\n')


def record_memory(root,device,step,stage):
    view=ttnn.get_memory_view(device,ttnn.BufferType.DRAM)
    row={'step':step,'stage':stage,'num_banks':view.num_banks,
         'allocated_per_bank':view.total_bytes_allocated_per_bank,
         'free_per_bank':view.total_bytes_free_per_bank,
         'largest_contiguous_free_per_bank':view.largest_contiguous_bytes_free_per_bank}
    with (root/'native_memory.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
    print('DEVICE_MEMORY '+json.dumps(row),flush=True)


def verify_export_memory(root,device):
    value=ttml.autograd.Tensor.from_numpy(torch.zeros(1,1,1024,1024).numpy(),ttnn.TILE_LAYOUT,ttnn.bfloat16)
    before=ttnn.get_memory_view(device,ttnn.BufferType.DRAM).total_bytes_allocated_per_bank
    native=ttnn.to_torch(value.get_value(ttml.autograd.PreferredPrecision.NATIVE)).float()
    after_native=ttnn.get_memory_view(device,ttnn.BufferType.DRAM).total_bytes_allocated_per_bank
    legacy=value.to_numpy(ttnn.float32)
    after_legacy=ttnn.get_memory_view(device,ttnn.BufferType.DRAM).total_bytes_allocated_per_bank
    assert torch.equal(native,torch.from_numpy(legacy))
    assert after_native==before and after_legacy>after_native
    row={'native_export_added_device_bytes_per_bank':after_native-before,
         'legacy_FULL_export_retained_device_bytes_per_bank':after_legacy-after_native,
         'host_values_bitwise_equal':True,'probe_shape':[1,1,1024,1024],
         'scope':'export cache retained memory confirmed; not isolated proof of all OOM contributions'}
    (root/'native_export_memory_probe.json').write_text(json.dumps(row,indent=2)+'\n')


def compare_features(cache,reference,length):
    rows=[]
    for layer,expected in enumerate(reference):
        for kind,actual,target in zip(['K','V'],cache[layer],expected):
            value=ttnn.to_torch(actual.get_value(ttml.autograd.PreferredPrecision.NATIVE))[:,:,:length].double()
            target=target[:,:,-length:].double()
            assert value.shape==target.shape and torch.isfinite(value).all()
            rows.append({'layer':layer,'kind':kind,'NRMSE':float((value-target).norm()/target.norm()),'max_abs':float((value-target).abs().max())})
    return rows


def main():
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/official_recipe_20261116')
    while not (root/'active_parameter_names.json').exists():time.sleep(5)
    assert not (root/'native_progress.json').exists()
    assert json.loads((root/'official_rotary_metadata_comparison.json').read_text())['passed']
    config=json.loads((root/'expert_config.json').read_text())
    names=json.loads((root/'active_parameter_names.json').read_text());assert len(names)==250
    weights=torch.load(root/'initial_weights.pt',weights_only=True,mmap=True,map_location='cpu')
    paths=[Path('tenstorrent/official_recipe_metadata.py'),Path('tenstorrent/official_recipe_conditioner.py'),Path(__file__),Path('experiments/run_official_recipe_native.py'),Path('tenstorrent/official_recipe_fm.py'),Path('tenstorrent/autocast_fm.py'),
        Path('tenstorrent/ttml_qwen_conditioner.py'),Path('tenstorrent/ttml_qwen_language.py'),Path('tenstorrent/ttml_qwen_vision.py'),
        Path('tenstorrent/qwen_metadata.py'),Path('tenstorrent/vision_fp32.py'),Path('tenstorrent/gradient_accum.py'),
        Path('tenstorrent/clip_grad.py'),*Path('tenstorrent/kernels').glob('resident_program*')]
    sources={str(p.resolve()):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths}
    report={'completed':False,'stage':'opening PCI5','actual_optimizer_updates':0,'target_updates':1000000,
        'effective_batch':64,'physical_microbatch':1,'CPU_Qwen_feature_cache_used_for_training':False,
        'frozen_Qwen_forward':'NPU','trainable_FM_forward_backward_AdamW':'NPU',
        'parameter_dtype':'BF16','optimizer_master_dtype':'FP32','optimizer_gradient_rounding':'BF16 at global batch64 boundary',
        'learning_rate':1e-4,'scheduler':'constant','source_sha256':sources,'initialization_sha256':hashlib.file_digest((root/'initial_weights.pt').open('rb'),'sha256').hexdigest(),
        'strict_numerical_equivalence_established':False,'started_utc':datetime.now(timezone.utc).isoformat(),'pid':os.getpid()}
    report['controlled_run']='BF16_rotary_matched_fresh_initialization'
    report['prior_attempt']='native_before_official_rotary_fix'
    report['prior_native_optimizer_updates_in_initialization']=0
    (root/'native_registration.json').write_text(json.dumps(report,indent=2)+'\n')
    (root/'native_progress.json').write_text(json.dumps(report,indent=2)+'\n')
    code="import glob,os,json;print(json.dumps([{'pid':int(p.split('/')[2]),'device':os.path.realpath(p)} for p in glob.glob('/proc/[0-9]*/fd/*') if os.path.exists(p) and os.path.realpath(p).startswith('/dev/tenstorrent/')]))"
    audit=subprocess.run(['sudo','-n','python3','-c',code],capture_output=True,text=True,check=True)
    owners=json.loads(audit.stdout)
    for pid in {row['pid'] for row in owners if row['device']=='/dev/tenstorrent/5'}:
        cmd=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
        assert cmd.strip()=='/opt/venvs/tools/bin/python /opt/venvs/tools/bin/tt-smi',cmd
    (root/'native_before_open_fd_audit.json').write_text(json.dumps({'holders':owners,'only_allowed_other_owner':'tt-smi monitoring process; no reset/kill'},indent=2)+'\n')
    assert not device_handles();context=ttml.autograd.AutoContext.get_instance();context.open_device([1,1],[0]);assert device_handles()==[5]
    device=context.get_device();verify_loss_contract(root,context)
    verify_export_memory(root,device)
    expert=OfficialRecipeFMExpert(config,weights)
    parameters=ttml.NamedParameters()
    for name in names:parameters[name]=expert.parameters[name]
    optimizer=ttml.optimizers.AdamWFullPrecision(parameters,ttml.optimizers.AdamWFullPrecisionConfig.make(lr=1e-4,beta1=.9,beta2=.999,epsilon=1e-8,weight_decay=.01))
    accumulator=Fp32GradientAccumulator(parameters);clip=Fp32ClipGradNorm(parameters,1.)
    gradient_shapes={tuple(p.get_value(ttml.autograd.PreferredPrecision.NATIVE).shape) for p in parameters.values()}
    zero_gradients={shape:ttnn.zeros(shape,dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device) for shape in gradient_shapes}
    source=Path('/data/s2/minseok/rdt2-assets/rdt2_vq');qconfig=Qwen2_5_VLConfig.from_pretrained(source,local_files_only=True)
    index=json.loads((source/'model.safetensors.index.json').read_text())['weight_map'];qweights={}
    for filename in sorted(set(index.values())):
        with safe_open(source/filename,framework='pt',device='cpu') as stream:
            for name in stream.keys():qweights[name]=stream.get_tensor(name)
    assert len(qweights)==729
    conditioner=OfficialRecipeQwenConditioner(qconfig,qweights);del qweights
    for p in conditioner.parameters.values():p.set_requires_grad(False)
    record_memory(root,device,0,'fresh model and optimizer; Qwen loaded')
    for step in range(1,1000001):
        path=root/'inputs'/f'batch_{step:09d}.pt'
        while not path.exists():time.sleep(2)
        batch=torch.load(path,weights_only=True,map_location='cpu');assert batch['step']==step and batch['target'].shape==(64,24,20)
        raw=batch['raw'];offset=0;losses=[];feature_seconds=[];begin=time.monotonic();accumulator.reset()
        for sample in range(64):
            context.reset_graph()
            for p in parameters.values():p.set_grad(zero_gradients[tuple(p.get_value(ttml.autograd.PreferredPrecision.NATIVE).shape)])
            valid=raw['attention_mask'][sample].bool()
            ids=raw['input_ids'][sample:sample+1,valid].clone();grid=raw['image_grid_thw'][sample:sample+1]
            patches=int(grid.prod());single={'input_ids':ids,'attention_mask':torch.ones_like(ids),
                'image_grid_thw':grid,'pixel_values':raw['pixel_values'][offset:offset+patches],
                'mm_token_type_ids':(ids==qconfig.image_token_id).long()};offset+=patches
            start=time.monotonic()
            if step==1 and sample==0:
                with no_grad():_,baseline,_,length=TTMLQwenConditioner.forward(conditioner,single,return_cache=True)
                baseline_rows=compare_features(baseline,batch['cpu_diagnostic_first_sample_cache'],length)
                del baseline,_
                context.reset_graph();conditioner.vision.trace.clear();conditioner.language.trace.clear();gc.collect()
            with no_grad():_,cache,_,length=conditioner.forward(single,return_cache=True)
            if step==1 and sample==0:
                corrected_rows=compare_features(cache,batch['cpu_diagnostic_first_sample_cache'],length)
                comparison={'scope':'first actual augmented example, valid tokens only; NPU same frozen weights before/after rotary metadata correction versus actual official CPU training features',
                    'baseline':baseline_rows,'corrected':corrected_rows,'baseline_max_KV_NRMSE':max(r['NRMSE'] for r in baseline_rows),'corrected_max_KV_NRMSE':max(r['NRMSE'] for r in corrected_rows),'full_numerical_equivalence_established':False}
                (root/'native_rotary_feature_comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')
                print('ROTARY_FEATURE_COMPARISON '+json.dumps({k:v for k,v in comparison.items() if k not in ['baseline','corrected']}),flush=True)
            selected=[cache[i] for i in config['selected_layers']]
            feature_seconds.append(time.monotonic()-start)
            padded=selected[0][0].get_value(ttml.autograd.PreferredPrecision.NATIVE).shape[-2]
            mask=torch.zeros(1,1,32,padded);mask[...,:length]=1
            cross_mask=ttml.autograd.Tensor.from_numpy(mask.numpy(),ttnn.TILE_LAYOUT,ttnn.float32)
            state,target,noise=[ttml.autograd.Tensor.from_numpy(batch[key][sample].detach().float().reshape(shape).numpy(),ttnn.TILE_LAYOUT,ttnn.bfloat16)
                for key,shape in [('states',(1,1,1,20)),('target',(1,1,24,20)),('noise',(1,1,24,20))]]
            for value in [state,target,noise,cross_mask]:value.set_requires_grad(False)
            timestep=ttnn.from_torch(batch['times'][sample].reshape(1,1,1,1),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
            loss=expert.loss(state,target,noise,timestep,selected,cross_mask)
            losses.append(float(loss.to_numpy(ttnn.float32,precision=ttml.autograd.PreferredPrecision.NATIVE).reshape(-1)[0]))
            assert torch.isfinite(torch.tensor(losses[-1]));Batch64Loss.apply(loss).backward(False)
            assert all(p.is_grad_initialized() and p.get_grad().dtype==ttnn.float32 for p in parameters.values())
            assert all(p.get_grad().buffer_address()!=zero_gradients[tuple(p.get_value(ttml.autograd.PreferredPrecision.NATIVE).shape)].buffer_address() for p in parameters.values())
            accumulator.add()
            report['stage']=f'official NPU update {step}/1000000 sample {sample+1}/64'
            tmp=root/'native_progress.tmp';tmp.write_text(json.dumps(report,indent=2)+'\n');tmp.rename(root/'native_progress.json')
            print(report['stage'],losses[-1],flush=True)
            context.reset_graph();expert.trace.clear();conditioner.vision.trace.clear();conditioner.language.trace.clear()
            del cache,selected,loss,state,target,noise,cross_mask,timestep,_
        assert offset==raw['pixel_values'].shape[0]
        accumulator.dispatch(list(accumulator.sums.values()),2,1.)
        for name,p in parameters.items():p.set_grad(ttnn.typecast(ttnn.typecast(accumulator.sums[name],ttnn.bfloat16),ttnn.float32))
        accumulator.finished=True
        if step==1:
            gradients={name:from_ttml_layout(name,ttnn.to_torch(p.get_grad()),expert.original_shapes[name],expert.kv_heads,expert.head_dim) for name,p in parameters.items()}
            torch.save(gradients,root/'native_first_gradients.pt');del gradients
        norm=float(ttnn.to_torch(clip()).reshape(-1)[0]);assert torch.isfinite(torch.tensor(norm))
        optimizer.step();ttnn.synchronize_device(device)
        row={'step':step,'flow_loss_FP32':sum(losses)/64,'flow_loss_rounded_BF16':float(torch.tensor(sum(losses)/64).bfloat16()),
            'gradient_norm':norm,'learning_rate':optimizer.get_lr(),'seconds':time.monotonic()-begin,'Qwen_seconds':sum(feature_seconds)}
        with (root/'native_updates.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
        if step in (1,2,3) or step%5000==0:
            export={name:from_ttml_layout(name,ttnn.to_torch(p.get_value(ttml.autograd.PreferredPrecision.NATIVE)).float(),expert.original_shapes[name],expert.kv_heads,expert.head_dim) for name,p in expert.parameters.items()}
            torch.save(export,root/f'native_weights_step{step:09d}.pt');del export
            checkpointing.save_checkpoint(str(root/f'native_step{step:09d}.checkpoint'),model_params=expert.parameters,optimizer=optimizer,header={'updates':step,'recipe':'pinned official script','CPU_training_updates':0})
            checkpoints=sorted(p for p in root.glob('native_step*.checkpoint') if int(p.name[11:20])>=5000)
            for old in checkpoints[:-40]:
                old_step=int(old.name[11:20]);old.unlink();(root/f'native_weights_step{old_step:09d}.pt').unlink()
        context.reset_graph();expert.autocast_plans.clear();expert.trace.clear()
        for p in parameters.values():p.set_grad(zero_gradients[tuple(p.get_value(ttml.autograd.PreferredPrecision.NATIVE).shape)])
        gc.collect();ttnn.synchronize_device(device)
        record_memory(root,device,step,'after optimizer/checkpoint; plans and sample references released')
        assert all(hashlib.file_digest(Path(name).open('rb'),'sha256').hexdigest()==digest for name,digest in sources.items())
        report.update(actual_optimizer_updates=step,stage=f'official NPU update {step}/1000000 complete',last_update=row,all_declared_sources_unchanged=True)
        tmp=root/'native_progress.tmp';tmp.write_text(json.dumps(report,indent=2)+'\n');tmp.rename(root/'native_progress.json')
        if step>2:path.unlink()
    context.reset_graph();ttml.close_device_mesh()
    report.update(completed=True,stage='all1000000 official-recipe native updates complete')
    (root/'native_progress.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
