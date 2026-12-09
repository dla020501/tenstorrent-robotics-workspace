"""Real shard batches, native RNG/FP32 accumulation, AdamW and cursor resume.

Exercises the production trainer with two samples per update, two distinct
batches, original cosine warmup and CPU AdamW on actual native gradients.
FP32 defaults are checked separately from preserved historical BF16 evidence.
Original BF16 all-parameter CPU VJP failures are not waived.
"""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'

import torch
import ttnn
import ttml
from transformers import get_scheduler
from tenstorrent.train_fm import NativeFMTrainer
from tenstorrent.verify_fm_device import device_handles,fingerprint_training_state


def main(resume=False,dtype=ttnn.float32):
    torch.set_num_threads(4)
    output=Path('/data/s2/minseok/rdt2-assets/evidence')/('fm_fp32_shard_training_device' if dtype==ttnn.float32 else 'fm_bf16_shard_regression_device')
    output.mkdir(exist_ok=True)
    result=output/('resume_result.json' if resume else 'result.json')
    report={'passed':False,'pid':os.getpid(),'restricted_pci_device':5,'resume_process':resume,'scope':__doc__,
        'stage':'opening device and staging production trainer','steps':[],'original_cpu_vjp_gates_waived':False}
    result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        report['opened_device_files']=device_handles();assert report['opened_device_files']==[5]
        trainer=NativeFMTrainer(batch_size=2,learning_rate=1e-4,total_steps=10000,schedule='cosine',warmup_steps=500,dtype=dtype)
        report['fm_dtype']=str(dtype)
        report['source_sha256']=trainer.source_sha256
        report['dataset_fingerprint']=trainer.data.fingerprint;report['dataset_samples']=len(trainer.data)
        checkpoint=output/'step1.checkpoint'
        if resume:
            parent=json.loads((output/'result.json').read_text());assert parent['execution_completed']
            assert not Path('/proc',str(parent['pid'])).exists()
            trainer.load(checkpoint)
            assert trainer.completed_steps==1 and trainer.data.consumed==2
            assert trainer.data.indices(2)==parent['next_batch_after_step1']
        masters=trainer.optimizer.get_state_dict()['master_weights'] if resume else trainer.parameters
        references={name:torch.from_numpy(masters[name].to_numpy(ttnn.float32,precision=ttml.autograd.PreferredPrecision.NATIVE)).clone().requires_grad_()
                    for name in trainer.parameters}
        cpu_optimizer=torch.optim.AdamW(list(references.values()),lr=1e-4,betas=(0.9,0.999),eps=1e-8,weight_decay=0.01,foreach=False)
        cpu_scheduler=get_scheduler('cosine',cpu_optimizer,num_warmup_steps=500,num_training_steps=10000)
        if resume:
            cpu_optimizer.load_state_dict(torch.load(output/'cpu_optimizer_step1.pt',weights_only=True))
            cpu_scheduler.load_state_dict(torch.load(output/'cpu_scheduler_step1.pt',weights_only=True))
        for step in ([1] if resume else [0,1]):
            expected_indices=trainer.data.indices(2)
            expected_keys=[trainer.data.samples[i][1] for i in expected_indices]
            report['stage']=f'production shard batch forward/backward/update step {step+1}';result.write_text(json.dumps(report,indent=2))
            expected_lr=cpu_scheduler.get_last_lr()[0]
            record=trainer.step();report['steps'].append(record)
            assert record['keys']==expected_keys and len(set(record['keys']))==2
            assert record['sample_ordinals']==[2*step,2*step+1]
            assert record['consumed_samples']==2*(step+1)
            assert record['learning_rate']==float(torch.tensor(expected_lr))
            assert record['accumulation_programs']==3 and record['clipping_programs']==3
            frozen=[p for component in [trainer.conditioner.vision,trainer.conditioner.language] for p in component.parameters.values()]
            assert len(frozen)==729 and all(not p.is_grad_initialized() for p in frozen)
            assert {name for name,p in trainer.expert.parameters.items() if p.is_grad_initialized()}==set(trainer.parameters)
            clipped_squared=0.0
            for name,p in trainer.parameters.items():
                assert p.get_grad().dtype==ttnn.float32
                value=ttnn.to_torch(p.get_grad()).float();assert bool(torch.isfinite(value).all()),name
                references[name].grad=value.clone();clipped_squared+=float(value.double().square().sum())
            record['gradient_norm_after_clip']=clipped_squared**0.5
            assert record['gradient_norm_after_clip']<=1.0+2e-5
            cpu_optimizer.step();cpu_scheduler.step()
            assert trainer.optimizer.get_lr()==float(torch.tensor(cpu_scheduler.get_last_lr()[0]))
            state=trainer.optimizer.get_state_dict();record['optimizer_max_abs']={field:0.0 for field in ['master_weights','exp_avg','exp_avg_sq']}
            for name,p in trainer.parameters.items():
                reference=references[name]
                for field,target in [('master_weights',reference.detach()),('exp_avg',cpu_optimizer.state[reference]['exp_avg']),('exp_avg_sq',cpu_optimizer.state[reference]['exp_avg_sq'])]:
                    actual=torch.from_numpy(state[field][name].to_numpy(ttnn.float32))
                    record['optimizer_max_abs'][field]=max(record['optimizer_max_abs'][field],float((actual-target).abs().max()))
                    torch.testing.assert_close(actual,target,atol=2e-7 if field=='master_weights' else 2e-6,rtol=5e-4)
                visible=torch.from_numpy(p.to_numpy(ttnn.float32,precision=ttml.autograd.PreferredPrecision.NATIVE))
                master=torch.from_numpy(state['master_weights'][name].to_numpy(ttnn.float32))
                expected_visible=master if dtype==ttnn.float32 else master.bfloat16().float()
                assert torch.equal(visible.view(torch.int32),expected_visible.view(torch.int32)),name
            record['all_250_gradients_and_729_frozen_parameters_checked']=True
            result.write_text(json.dumps(report,indent=2))
            if step==0:
                report['stage']='atomic model/optimizer/data cursor checkpoint';result.write_text(json.dumps(report,indent=2))
                trainer.save(checkpoint)
                assert not checkpoint.with_name(checkpoint.name+'.tmp').exists()
                report['checkpoint_bytes']=checkpoint.stat().st_size
                report['next_batch_after_step1']=trainer.data.indices(2)
                torch.save(cpu_optimizer.state_dict(),output/'cpu_optimizer_step1.pt')
                torch.save(cpu_scheduler.state_dict(),output/'cpu_scheduler_step1.pt')
        fingerprints=fingerprint_training_state(trainer.expert.parameters,trainer.optimizer)
        report['fingerprinted_tensors']=len(fingerprints['tensors']);assert report['fingerprinted_tensors']==1042
        report['final_data_state']=trainer.data.state_dict();report['final_scheduler_state']=trainer.scheduler.state_dict()
        (output/('resumed_state.json' if resume else 'uninterrupted_state.json')).write_text(json.dumps(fingerprints,indent=2))
        if resume:
            expected=json.loads((output/'uninterrupted_state.json').read_text())
            assert fingerprints==expected
            assert report['steps'][0]==parent['steps'][1]
            assert report['final_data_state']==parent['final_data_state']
            assert report['final_scheduler_state']==parent['final_scheduler_state']
            report['fresh_process_resume_exact']=True;report['passed']=True
        else:
            assert len({key for step in report['steps'] for key in step['keys']})==4
            report['execution_completed']=True
        report['stage']='complete' if resume else 'waiting for fresh-process resume'
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
    if resume:
        parent['functional_shard_training_passed']=True;parent['fresh_process_resume_exact']=True
        parent['stage']='real-data batches and exact model/optimizer/sampler/schedule resume passed; original CPU VJP qualification remains open'
        (output/'result.json').write_text(json.dumps(parent,indent=2))
        checkpoint.unlink();(output/'cpu_optimizer_step1.pt').unlink();(output/'cpu_scheduler_step1.pt').unlink()


if __name__=='__main__':main()
