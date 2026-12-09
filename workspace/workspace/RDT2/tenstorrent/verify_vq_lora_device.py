"""Whole VQ LoRA with fused SwiGLU, Trainer semantics and exact resume.

All 584 original-target adapter tensors train; all 729 pretrained tensors
freeze. CPU AdamW independently checks the actual native gradient updates.
This is a bounded single-sample functional training check, not robot quality
or all-parameter cross-backend gradient equivalence.
"""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES'] = '5'
os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'

import torch
from safetensors import safe_open
from transformers import Qwen2_5_VLConfig,get_scheduler
from tenstorrent.lr_schedule import CosineWarmup


def main(resume=False):
    torch.set_num_threads(4)
    source = Path('/data/s2/minseok/rdt2-assets/rdt2_vq')
    root = Path('/data/s2/minseok/rdt2-assets/evidence/vq_lora_swiglu_device')
    root.mkdir(exist_ok=True)
    e = torch.load(root.parent/'vq_training_inputs/evidence.pt',weights_only=True)['samples'][0]
    adapters = torch.load(root.parent/'lora_reference/initial_adapters.pt',weights_only=True)
    reference_report = json.loads((root.parent/'lora_reference/result.json').read_text())
    weights = {}
    index = json.loads((source/'model.safetensors.index.json').read_text())['weight_map']
    for shard in sorted(set(index.values())):
        with safe_open(source/shard,framework='pt',device='cpu') as stream:
            for name in stream.keys():
                weights[name] = stream.get_tensor(name)
    assert set(weights) == set(index)
    cfg = Qwen2_5_VLConfig.from_pretrained(source,local_files_only=True)
    import ttnn
    import ttml
    import ttml.checkpointing as checkpointing
    from ttml.common.utils import no_grad
    from tenstorrent.ttml_qwen_conditioner import TTMLQwenConditioner
    from tenstorrent.clip_grad import Fp32ClipGradNorm
    from tenstorrent.verify_fm_device import device_handles,fingerprint_training_state
    report = {'passed':False,'pid':os.getpid(),'restricted_pci_device':5,'scope':__doc__,
              'resume_process':resume,'sample_key':e['key'],'steps':[],
              'training_config':{'rank':8,'alpha':8,'dropout':0.1,'learning_rate':1e-4,
                  'betas':[0.9,0.999],'epsilon':1e-8,'weight_decay':0.01,'gradient_clipping':1.0,
                  'scheduler':{'type':'cosine','warmup_steps':500,'total_steps':10000}},
              'source_sha256':{str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
                  [Path('tenstorrent')/name for name in ['ttml_qwen_conditioner.py','ttml_qwen_vision.py','ttml_qwen_language.py',
                   'ttml_lora.py','clip_grad.py','lr_schedule.py','kernels/clip_grad_compute.cpp',
                   'kernels/clip_grad_reader.cpp','kernels/clip_grad_writer.cpp','sfpu_swiglu.py',
                   'kernels/sfpu_swiglu_compute.cpp','kernels/sfpu_swiglu_reader.cpp','kernels/sfpu_swiglu_writer.cpp']]},
              'sdk_patch_sha256':hashlib.sha256(Path('tenstorrent/patches/ttml_native_precision_adamw.patch').read_bytes()).hexdigest(),
              'stage':'opening device'}
    result = root/('resume_result.json' if resume else 'result.json')
    result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context = ttml.autograd.AutoContext.get_instance()
    start = time.monotonic()
    context.open_device([1,1],[0])
    try:
        report['opened_device_files'] = device_handles()
        assert report['opened_device_files'] == [5]
        report['stage'] = 'staging complete frozen checkpoint and all LoRA targets'
        result.write_text(json.dumps(report,indent=2))
        model = TTMLQwenConditioner(cfg,weights)
        parameters = model.enable_lora(adapters)
        frozen = [p for component in [model.vision,model.language] for p in component.parameters.values()]
        assert len(frozen) == 729 and all(not p.get_requires_grad() for p in frozen)
        report['trainable_tensors'],report['trainable_parameters'] = len(parameters),sum(x.numel() for x in adapters.values())
        report['frozen_tensors'] = len(frozen)
        optimizer = ttml.optimizers.AdamWFullPrecision(parameters,
            ttml.optimizers.AdamWFullPrecisionConfig.make(lr=1e-4,beta1=0.9,beta2=0.999,epsilon=1e-8,weight_decay=0.01))
        scheduler = CosineWarmup(optimizer)
        clip = Fp32ClipGradNorm(parameters,1.0)
        checkpoint = root/'step1.checkpoint'
        if resume:
            parent = json.loads((root/'result.json').read_text())
            assert parent['execution_completed']
            assert parent['source_sha256'] == report['source_sha256']
            assert parent['sdk_patch_sha256'] == report['sdk_patch_sha256']
            header = checkpointing.load_checkpoint(str(checkpoint),model_params=parameters,optimizer=optimizer)
            assert set(header) == {'step','next_dropout_step','lr_scheduler'}
            assert header['step'] == header['next_dropout_step'] == 1
            scheduler.load_state_dict(header['lr_scheduler'])
            assert all(p.get_value(ttml.autograd.PreferredPrecision.NATIVE).dtype == ttnn.float32
                       for p in parameters.values())
            report['checkpoint_visible_dtypes_preserved'] = True
        references = {name:torch.from_numpy(p.to_numpy(ttnn.float32,precision=ttml.autograd.PreferredPrecision.NATIVE)).reshape_as(adapters[name]).clone().requires_grad_()
                      for name,p in parameters.items()}
        cpu_optimizer = torch.optim.AdamW(list(references.values()),lr=1e-4,betas=(0.9,0.999),eps=1e-8,weight_decay=0.01)
        cpu_scheduler = get_scheduler('cosine',cpu_optimizer,num_warmup_steps=500,num_training_steps=10000)
        if resume:
            previous = torch.load(root/'cpu_optimizer_step1.pt',weights_only=True)
            cpu_optimizer.load_state_dict(previous)
            cpu_scheduler.load_state_dict(torch.load(root/'cpu_scheduler_step1.pt',weights_only=True))
        for step in ([1] if resume else [0,1]):
            optimizer.zero_grad()
            context.reset_graph()
            model.set_lora_step(step,training=True)
            report['stage'] = f'full native training forward step {step+1}'
            result.write_text(json.dumps(report,indent=2))
            hidden,_,_,_ = model.forward(e['inputs'])
            loss,_ = model.language.causal_loss(hidden,e['inputs']['labels'])
            scalar = float(loss.to_numpy(ttnn.float32).reshape(-1)[0])
            lr = optimizer.get_lr()
            expected_lr = cpu_scheduler.get_last_lr()[0]
            assert lr == float(torch.tensor(expected_lr)),(lr,expected_lr)
            record = {'step':step+1,'loss':scalar,'learning_rate':lr,'expected_learning_rate':expected_lr}
            report['steps'].append(record)
            report['stage'] = f'full native training backward step {step+1}'
            result.write_text(json.dumps(report,indent=2))
            loss.backward(False)
            assert all(p.is_grad_initialized() for p in parameters.values())
            assert all(not p.is_grad_initialized() for p in frozen)
            record['all_584_adapter_gradients_present'] = True
            record['all_729_frozen_gradients_absent'] = True
            nonzero = 0
            for name,p in parameters.items():
                assert p.get_grad().dtype == ttnn.float32,name
                value = ttnn.to_torch(p.get_grad()).float().reshape_as(adapters[name])
                assert bool(torch.isfinite(value).all()),name
                nonzero += int(bool(value.any()))
                references[name].grad = value.clone()
            record['nonzero_adapter_gradients'] = nonzero
            assert nonzero > 0
            expected_norm = torch.nn.utils.clip_grad_norm_(list(references.values()),1.0)
            norm = ttnn.to_torch(clip()).reshape(())
            torch.testing.assert_close(norm,expected_norm,atol=1e-6,rtol=5e-6)
            record['gradient_norm_before_clip'] = float(norm)
            record['expected_gradient_norm_before_clip'] = float(expected_norm)
            record['clip_program_calls'] = 3
            squared_norm = 0.0
            for name,p in parameters.items():
                actual = ttnn.to_torch(p.get_grad()).reshape_as(adapters[name])
                torch.testing.assert_close(actual,references[name].grad,atol=1e-7,rtol=2e-5)
                squared_norm += float(actual.double().square().sum())
            record['gradient_norm_after_clip'] = squared_norm**0.5
            assert record['gradient_norm_after_clip'] <= 1.0+2e-5
            context.reset_graph()
            model.vision.trace.clear()
            model.language.trace.clear()
            report['stage'] = f'native AdamW and independent update check step {step+1}'
            result.write_text(json.dumps(report,indent=2))
            optimizer.step()
            cpu_optimizer.step()
            scheduler.step()
            cpu_scheduler.step()
            record['next_learning_rate'] = optimizer.get_lr()
            assert optimizer.get_lr() == float(torch.tensor(cpu_scheduler.get_last_lr()[0]))
            state = optimizer.get_state_dict()
            record['optimizer_max_abs'] = {'master_weights':0.0,'exp_avg':0.0,'exp_avg_sq':0.0}
            for name,p in parameters.items():
                assert p.get_value(ttml.autograd.PreferredPrecision.NATIVE).dtype == ttnn.float32,name
                reference = references[name]
                for field,expected in [('master_weights',reference.detach()),
                        ('exp_avg',cpu_optimizer.state[reference]['exp_avg']),('exp_avg_sq',cpu_optimizer.state[reference]['exp_avg_sq'])]:
                    actual = torch.from_numpy(state[field][name].to_numpy(ttnn.float32)).reshape_as(expected)
                    record['optimizer_max_abs'][field] = max(record['optimizer_max_abs'][field],(actual-expected).abs().max().item())
                    torch.testing.assert_close(actual,expected,atol=2e-7 if field == 'master_weights' else 2e-6,rtol=5e-4)
            if step == 0:
                report['stage'] = 'saving all adapters and optimizer states'
                result.write_text(json.dumps(report,indent=2))
                checkpointing.save_checkpoint(str(checkpoint),model_params=parameters,optimizer=optimizer,
                                              header={'step':1,'next_dropout_step':1,'lr_scheduler':scheduler.state_dict()})
                torch.save(cpu_optimizer.state_dict(),root/'cpu_optimizer_step1.pt')
                torch.save(cpu_scheduler.state_dict(),root/'cpu_scheduler_step1.pt')
                report['checkpoint_bytes'] = checkpoint.stat().st_size
        fingerprints = fingerprint_training_state(parameters,optimizer)
        (root/('resumed_state.json' if resume else 'uninterrupted_state.json')).write_text(json.dumps(fingerprints,indent=2))
        report['fingerprinted_tensors'] = len(fingerprints['tensors'])
        previous = json.loads((root.parent/'vq_lora_trainer_device/uninterrupted_state.json').read_text())
        report['pre_fusion_training_state_exact'] = fingerprints == previous
        assert report['pre_fusion_training_state_exact']
        report['lr_scheduler_state'] = scheduler.state_dict()
        if resume:
            expected = json.loads((root/'uninterrupted_state.json').read_text())
            assert fingerprints == expected
            assert report['steps'][0]['loss'] == parent['steps'][1]['loss']
            assert report['lr_scheduler_state'] == parent['lr_scheduler_state']
            report['fresh_process_resume_exact'] = True
            report['passed'] = True
        else:
            report['stage'] = 'native evaluation after both updates'
            result.write_text(json.dumps(report,indent=2))
            model.set_lora_step(2,training=False)
            with no_grad():
                hidden,_,_,_ = model.forward(e['inputs'])
                final_loss,_ = model.language.causal_loss(hidden,e['inputs']['labels'])
            report['final_eval_loss'] = float(final_loss.to_numpy(ttnn.float32).reshape(-1)[0])
            baseline = json.loads((root.parent/'vq_lora_trainer_device/result.json').read_text())
            report['pre_fusion_losses_exact'] = ([s['loss'] for s in report['steps']] ==
                [s['loss'] for s in baseline['steps']] and report['final_eval_loss'] == baseline['final_eval_loss'])
            assert report['pre_fusion_losses_exact']
            report['functional_loss_decreased'] = report['final_eval_loss'] < report['steps'][0]['loss']
            # At step one the original 500-step warmup uses LR=0. Two steps
            # therefore do not require a visible BF16 scalar loss decrease.
            assert bool(torch.isfinite(torch.tensor(report['final_eval_loss'])))
            assert abs(report['steps'][0]['loss']-reference_report['initial_eval_loss']) <= 0.05
            report['execution_completed'] = True
        report['stage'] = 'complete' if resume else 'waiting for fresh-process resume'
    finally:
        context.reset_graph()
        ttml.close_device_mesh()
        report['device_session_seconds'] = time.monotonic()-start
        result.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
    if resume:
        parent['fresh_process_resume_exact'] = True
        parent['passed'] = True
        parent['stage'] = 'Trainer clipping/schedule, optimizer and resume checks passed; global gradient/robot quality qualification separate'
        (root/'result.json').write_text(json.dumps(parent,indent=2))
        checkpoint.unlink()
        print(json.dumps({'passed':True,'scope':__doc__,'initial_loss':parent['steps'][0]['loss'],
                         'final_eval_loss':parent['final_eval_loss'],'fresh_process_resume_exact':True},indent=2),flush=True)


if __name__ == '__main__':
    main()
