"""Real-image FM loss through checkpointed Qwen KV, LoRA and full FM AdamW.

One bounded joint-graph diagnostic, not an upstream joint-training recipe.
Uses prefix-only conditioning from teacher-forced 448-row Qwen inputs so no
future action labels enter FM. Original CPU gradient gates remain separate.
"""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'

import torch
from safetensors import safe_open
from transformers import Qwen2_5_VLConfig


def main(resume=False):
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence')
    output=root/'qwen_fm_training_device'
    output.mkdir(exist_ok=True)
    training=torch.load(root/'vq_training_inputs/evidence.pt',weights_only=True)['samples'][0]
    reference=torch.load(root/'qwen_language_reference/evidence.pt',weights_only=True)
    fixture=torch.load('outputs/tenstorrent/real_fixture/fm_inputs.pt',weights_only=True)
    prefix=reference['raw_inputs']['input_ids'].shape[-1]
    assert prefix==404 and torch.equal(training['inputs']['input_ids'][:,:prefix],reference['raw_inputs']['input_ids'])
    source=Path('/data/s2/minseok/rdt2-assets/rdt2_vq')
    index=json.loads((source/'model.safetensors.index.json').read_text())['weight_map']
    weights={}
    for shard in sorted(set(index.values())):
        with safe_open(source/shard,framework='pt',device='cpu') as stream:
            for name in stream.keys():weights[name]=stream.get_tensor(name)
    cfg=Qwen2_5_VLConfig.from_pretrained(source,local_files_only=True)
    checkpoint=Path('outputs/tenstorrent/checkpoint')
    fm_cfg=json.loads((checkpoint/'source.json').read_text())['config']
    fm_weights=torch.load((checkpoint/'weights_path.txt').read_text(),weights_only=True,mmap=True,map_location='cpu')
    adapters=torch.load(root/'lora_reference/initial_adapters.pt',weights_only=True)
    import ttnn
    import ttml
    import ttml.checkpointing as checkpointing
    from tenstorrent.ttml_qwen_conditioner import TTMLQwenConditioner
    from tenstorrent.ttml_fm import TTMLFMExpert
    from tenstorrent.clip_grad import Fp32ClipGradNorm
    from tenstorrent.verify_fm_device import device_handles,fingerprint_training_state
    paths=[Path('tenstorrent')/name for name in ['ttml_qwen_conditioner.py','ttml_qwen_language.py','ttml_qwen_vision.py',
        'ttml_lora.py','ttml_ops.py','ttml_fm.py','resident_expert.py','resident_block.py','projected_attention.py',
        'resident_program.py','clip_grad.py']]+list(Path('tenstorrent/kernels').glob('resident_program*'))
    result=output/('resume_result.json' if resume else 'result.json')
    report={'passed':False,'pid':os.getpid(),'restricted_pci_device':5,'resume_process':resume,'scope':__doc__,
        'sample_key':training['key'],'prefix_tokens':prefix,'padded_tokens':448,'steps':[],
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        'training_config':{'learning_rate':1e-5,'weight_decay':0.01,'betas':[0.9,0.999],'epsilon':1e-8,
            'clip_grad_norm':1.0,'lora_rank':8,'lora_alpha':8,'lora_dropout':0.1,'objective':'FM MSE only; diagnostic fixed fixture'},
        'original_cpu_gradient_gates_waived':False,'stage':'opening device'}
    result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance()
    start=time.monotonic();context.open_device([1,1],[0])
    try:
        device=context.get_device();report['opened_device_files']=device_handles()
        assert report['opened_device_files']==[5]
        report['stage']='staging native conditioner, FM weights and optimizer'
        result.write_text(json.dumps(report,indent=2))
        conditioner=TTMLQwenConditioner(cfg,weights)
        lora=conditioner.enable_lora(adapters)
        expert=TTMLFMExpert(fm_cfg,fm_weights)
        frozen=[p for component in [conditioner.vision,conditioner.language] for p in component.parameters.values()]
        parameters=ttml.NamedParameters();all_parameters=ttml.NamedParameters()
        for name,p in lora.items():
            all_parameters['vq.'+name]=p
            if name.startswith('visual.') or int(name.split('.')[2])<14:parameters['vq.'+name]=p
        for name,p in expert.parameters.items():
            all_parameters['fm.'+name]=p
            if not any(name==f'model.blocks.{i}.{suffix}' for i in range(14)
                       for suffix in ['cond_norm.weight','cross_attn.wkv.weight','cross_attn.norm_k.weight']):parameters['fm.'+name]=p
        assert len(parameters)==638 and len(all_parameters)==876
        report['trainable_tensors']=len(parameters)
        report['expected_gradient_tensors']={'fm':250,'vq_lora':388}
        optimizer=ttml.optimizers.AdamWFullPrecision(parameters,
            ttml.optimizers.AdamWFullPrecisionConfig.make(lr=1e-5,beta1=0.9,beta2=0.999,epsilon=1e-8,weight_decay=0.01))
        clip=Fp32ClipGradNorm(parameters,1.0)
        saved=output/'step1.checkpoint'
        if resume:
            parent=json.loads((output/'result.json').read_text())
            assert parent['execution_completed'] and parent['source_sha256']==report['source_sha256']
            header=checkpointing.load_checkpoint(str(saved),model_params=all_parameters,optimizer=optimizer)
            assert header=={'step':1,'next_dropout_step':1}
        # Inputs/constants, not learned activations, are staged from the host.
        state,actions,noise=[ttml.autograd.Tensor.from_numpy(value.float().reshape(shape).numpy(),ttnn.TILE_LAYOUT,ttnn.bfloat16)
            for value,shape in [(fixture['state'],(1,1,1,20)),(fixture['actions'],(1,1,24,20)),(fixture['noise'],(1,1,24,20))]]
        timestep=ttnn.from_torch(fixture['timestep'].reshape(1,1,1,1),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
        mask_cpu=(torch.arange(448)<prefix).reshape(1,1,1,448).expand(1,1,32,448).float().contiguous()
        mask=ttml.autograd.Tensor.from_numpy(mask_cpu.numpy(),ttnn.TILE_LAYOUT,ttnn.bfloat16)
        masters=optimizer.get_state_dict()['master_weights'] if resume else parameters
        references={name:torch.from_numpy(masters[name].to_numpy(ttnn.float32,precision=ttml.autograd.PreferredPrecision.NATIVE)).clone().requires_grad_()
                    for name in parameters}
        cpu_optimizer=torch.optim.AdamW(list(references.values()),lr=1e-5,betas=(0.9,0.999),eps=1e-8,weight_decay=0.01,foreach=False)
        if resume:cpu_optimizer.load_state_dict(torch.load(output/'cpu_optimizer_step1.pt',weights_only=True))
        for step in ([1] if resume else [0,1]):
            optimizer.zero_grad();context.reset_graph();conditioner.set_lora_step(step,training=True)
            report['stage']=f'native image and checkpointed KV forward step {step+1}';result.write_text(json.dumps(report,indent=2))
            _,cache,_,length=conditioner.forward(training['inputs'],return_cache=True)
            assert length==433 and len(cache)==28
            selected=[cache[i] for i in fm_cfg['selected_layers']]
            assert all(p.get_requires_grad() for pair in selected for p in pair)
            loss=expert.loss(state,actions,noise,timestep,selected,mask)
            prediction=torch.from_numpy(expert.trace['prediction'].to_numpy(ttnn.float32))
            scalar=float(loss.to_numpy(ttnn.float32).reshape(-1)[0])
            record={'step':step+1,'loss':scalar}
            report['steps'].append(record)
            report['stage']=f'FM loss backward through all vision and first fourteen language layers step {step+1}'
            result.write_text(json.dumps(report,indent=2))
            loss.backward(False)
            assert {name for name,p in all_parameters.items() if p.is_grad_initialized()}==set(parameters)
            assert all(not p.is_grad_initialized() for p in frozen)
            record['all_expected_gradients_present']=True
            record['frozen_base_gradients_absent']=True
            cache_max=0.0
            for pair in selected:
                for p in pair:
                    value=ttnn.to_torch(p.get_grad()).float()
                    assert bool(torch.isfinite(value).all()) and bool(value.any())
                    assert not bool(value[:,:,prefix:].any())
                    cache_max=max(cache_max,float(value.abs().max()))
            record['all_28_kv_adjoints_finite_nonzero_and_prefix_only']=True
            record['cache_gradient_max_abs']=cache_max
            if step==0:
                # Detaching KV changes only the conditioner graph. Preserve
                # joint gradient handles while independently checking FM VJPs.
                joint={name:p.get_grad() for name,p in expert.parameters.items() if p.is_grad_initialized()}
                context.reset_graph()
                for name in joint:expert.parameters[name].set_grad(ttnn.zeros_like(joint[name]))
                detached=[tuple(ttml.autograd.create_tensor(p.get_value(ttml.autograd.PreferredPrecision.NATIVE),False) for p in pair) for pair in selected]
                isolated=expert.loss(state,actions,noise,timestep,detached,mask)
                assert float(isolated.to_numpy(ttnn.float32).reshape(-1)[0])==scalar
                assert torch.equal(torch.from_numpy(expert.trace['prediction'].to_numpy(ttnn.float32)).view(torch.int32),prediction.view(torch.int32))
                isolated.backward(False)
                different=[]
                for name,gradient in joint.items():
                    if not torch.equal(ttnn.to_torch(gradient).view(torch.int16),ttnn.to_torch(expert.parameters[name].get_grad()).view(torch.int16)):different.append(name)
                    expert.parameters[name].set_grad(gradient)
                assert not different,different
                record['detached_conditioner_prediction_loss_and_all_250_fm_vjps_exact']=True
            context.reset_graph()
            nonzero={'fm':0,'vq':0}
            for name,p in parameters.items():
                gradient=p.get_grad()
                assert gradient.dtype==(ttnn.bfloat16 if name.startswith('fm.') else ttnn.float32)
                # Accumulate/clip in FP32 before the FP32-master update.
                if gradient.dtype==ttnn.bfloat16:p.set_grad(ttnn.typecast(gradient,ttnn.float32))
                value=ttnn.to_torch(p.get_grad()).float()
                assert bool(torch.isfinite(value).all()),name
                nonzero[name.split('.')[0]]+=int(bool(value.any()))
                references[name].grad=value.clone()
            record['nonzero_gradients']=nonzero
            stable_norm=torch.stack([p.grad.double().norm() for p in references.values()]).norm()
            expected_norm=torch.nn.utils.clip_grad_norm_(list(references.values()),1.0)
            observed_norm=float(ttnn.to_torch(clip()).reshape(-1)[0])
            # Large BF16-derived tensors expose CPU FP32 vector-norm error.
            # Keep its original clipping/update oracle, but judge norm accuracy
            # with an independent FP64 reduction, retaining the stricter gate.
            torch.testing.assert_close(torch.tensor(observed_norm,dtype=torch.float64),stable_norm,atol=1e-7,rtol=5e-6)
            record['gradient_norm']=observed_norm
            record['gradient_norm_fp64']=stable_norm.item()
            record['gradient_norm_cpu_fp32']=expected_norm.item()
            record['cpu_fp32_norm_relative_error']=abs(expected_norm.item()-stable_norm.item())/stable_norm.item()
            record['clipping_max_abs']=0.0
            for name,p in parameters.items():
                actual=ttnn.to_torch(p.get_grad()).float()
                record['clipping_max_abs']=max(record['clipping_max_abs'],float((actual-references[name].grad).abs().max()))
                torch.testing.assert_close(actual,references[name].grad,atol=2e-7,rtol=2e-5)
            record['original_cpu_fp32_clipping_gradients_match']=True
            cpu_optimizer.step();optimizer.step()
            native=optimizer.get_state_dict()
            record['optimizer_max_abs']={'master_weights':0.0,'exp_avg':0.0,'exp_avg_sq':0.0,'visible':0.0}
            for name,p in parameters.items():
                expected=references[name]
                for field,target in [('master_weights',expected.detach()),('exp_avg',cpu_optimizer.state[expected]['exp_avg']),('exp_avg_sq',cpu_optimizer.state[expected]['exp_avg_sq'])]:
                    actual=torch.from_numpy(native[field][name].to_numpy(ttnn.float32))
                    record['optimizer_max_abs'][field]=max(record['optimizer_max_abs'][field],float((actual-target).abs().max()))
                    torch.testing.assert_close(actual,target,atol=2e-7 if field=='master_weights' else 2e-6,rtol=5e-4)
                visible=torch.from_numpy(p.to_numpy(ttnn.float32,precision=ttml.autograd.PreferredPrecision.NATIVE))
                master=torch.from_numpy(native['master_weights'][name].to_numpy(ttnn.float32))
                rounded=master.bfloat16().float() if name.startswith('fm.') else master
                assert torch.equal(visible.view(torch.int32),rounded.view(torch.int32)),name
            if step==0:
                report['stage']='saving joint model and optimizer checkpoint';result.write_text(json.dumps(report,indent=2))
                checkpointing.save_checkpoint(str(saved),model_params=all_parameters,optimizer=optimizer,header={'step':1,'next_dropout_step':1})
                torch.save(cpu_optimizer.state_dict(),output/'cpu_optimizer_step1.pt')
                report['checkpoint_bytes']=saved.stat().st_size
        fingerprints=fingerprint_training_state(all_parameters,optimizer)
        report['fingerprinted_tensors']=len(fingerprints['tensors'])
        assert report['fingerprinted_tensors']==2790
        if resume:
            expected=json.loads((output/'uninterrupted_state.json').read_text())
            assert fingerprints==expected
            assert report['steps'][0]['loss']==parent['steps'][1]['loss']
            report['fresh_process_resume_exact']=True;report['passed']=True
        else:
            (output/'uninterrupted_state.json').write_text(json.dumps(fingerprints,indent=2))
            report['execution_completed']=True
        report['stage']='complete' if resume else 'waiting for fresh-process resume'
    finally:
        context.reset_graph();ttml.close_device_mesh()
        report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
    if resume:
        parent['fresh_process_resume_exact']=True;parent['functional_joint_training_passed']=True
        parent['stage']='joint-graph functional update and resume passed; original cross-backend numerical gates remain open'
        # The diagnostic cannot mark global gradient qualification complete.
        (output/'result.json').write_text(json.dumps(parent,indent=2))
        saved.unlink()
        (output/'cpu_optimizer_step1.pt').unlink()


if __name__=='__main__':
    main()
