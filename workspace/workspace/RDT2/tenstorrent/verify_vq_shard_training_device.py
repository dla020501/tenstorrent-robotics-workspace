"""Four real shard samples, full VQ weighted batches and exact cursor/LR replay.

Uses the production NativeVQTrainer, two samples per update, all 729 trainable
parameters, original cosine warmup, and a fresh native-only replay. Tensor
optimizer/accumulation CPU oracles are qualified separately; this integrates
actual image/token data, the complete training graph and checkpoint state.
"""
import hashlib
import json
import math
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'

import numpy as np
import torch
import ttnn
import ttml
from transformers import get_scheduler
from tenstorrent.train_vq import NativeVQTrainer
from tenstorrent.verify_full_vq_offload_device import Progress,fingerprint,UpdateOracle
from tenstorrent.verify_fusion_device import device_handles


def run(resume=False,checkpoint_fd=None,vision_dtype='float32',optimizer_oracle=True,language_compute_dtype='float32'):
    torch.set_num_threads(4)
    assert language_compute_dtype in ('bfloat16','float32')
    root=Path('/data/s2/minseok/rdt2-assets/evidence')/('vq_mlp_weight_gradient_shard_training_device' if language_compute_dtype=='float32' else
        'vq_fp32_vision_shard_training_device' if vision_dtype=='float32' else 'vq_bf16_shard_regression_device')
    root.mkdir(exist_ok=True)
    result=root/('resume_result.json' if resume else 'result.json')
    report={'passed':False,'scope':__doc__,'pid':os.getpid(),'restricted_pci_device':5,'resume_process':resume,
        'steps':[],'step_wall_seconds':[],'original_cpu_gradient_gates_waived':False,'checkpoint_storage':'NVMe regular-file checkpoint',
        'verifier_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'cpu_optimizer_oracle_enabled':optimizer_oracle and not resume}
    if language_compute_dtype=='float32':
        qualification_path=root.parent/'vq_global_mlp_weight_gradient_production_device/result.json'
        qualification=json.loads(qualification_path.read_text());assert qualification['passed']
        assert qualification['vision_dtype']==vision_dtype=='float32'
        assert qualification['language_compute_dtype']==language_compute_dtype
        assert qualification['production_backend_substitution'] is False
        report['independent_global_gradient_validation_passed']=True
        report['independent_global_gradient_validation']=str(qualification_path)
        report['independent_global_gradient_result_sha256']=hashlib.sha256(qualification_path.read_bytes()).hexdigest()
    progress=Progress(report,result);progress.update('opening device and staging production VQ trainer')
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        report['opened_device_files']=device_handles();assert report['opened_device_files']==[5]
        trainer=NativeVQTrainer(batch_size=2,learning_rate=1e-5,total_steps=10000,warmup_steps=500,
            progress=progress.update,vision_dtype=vision_dtype,language_compute_dtype=language_compute_dtype)
        report['vision_dtype']=vision_dtype;report['language_dtype']='bfloat16'
        report['language_compute_dtype']=language_compute_dtype;report['optimizer_oracles']=[]
        assert all(p.get_value(ttml.autograd.PreferredPrecision.NATIVE).dtype==
            (ttnn.float32 if vision_dtype=='float32' and name.startswith('visual.') else ttnn.bfloat16)
            for name,p in trainer.parameters.items())
        report.update(source_sha256=trainer.source_sha256,dataset_fingerprint=trainer.data.fingerprint,
            dataset_samples=len(trainer.data),trainable_parameters=trainer.parameter_count,trainable_tensors=len(trainer.parameters),decay_tensors=len(trainer.decay_names),no_decay_tensors=len(trainer.parameters)-len(trainer.decay_names))
        if language_compute_dtype=='float32':assert qualification['source_sha256']==trainer.source_sha256
        if resume:
            parent=json.loads((root/'result.json').read_text());assert parent['execution_completed']
            assert not Path('/proc',str(parent['pid'])).exists()
            assert parent['source_sha256']==trainer.source_sha256
            assert parent['verifier_sha256']==report['verifier_sha256']
            with os.fdopen(os.dup(checkpoint_fd),'rb') as stream:
                stream.seek(0);trainer.load(stream)
            assert trainer.completed_steps==1 and trainer.data.consumed==2
            assert trainer.data.indices(2)==parent['next_batch_after_step1']
        # Only a scalar scheduler oracle; no CPU model/gradient/update path.
        dummy=torch.nn.Parameter(torch.zeros(1))
        cpu_optimizer=torch.optim.AdamW([dummy],lr=1e-5)
        cpu_scheduler=get_scheduler('cosine',cpu_optimizer,num_warmup_steps=500,num_training_steps=10000)
        for _ in range(trainer.completed_steps):
            dummy.grad=torch.zeros_like(dummy);cpu_optimizer.step();cpu_scheduler.step()
        for step in ([1] if resume else [0,1]):
            expected_indices=trainer.data.indices(2)
            expected_keys=[trainer.data.samples[i][1] for i in expected_indices]
            lr=float(np.float32(cpu_scheduler.get_last_lr()[0]))
            progress.update(f'real VQ shard batch step {step+1}')
            oracle=UpdateOracle(trainer.optimizer,{}) if optimizer_oracle and not resume else None
            ttnn.synchronize_device(context.get_device());begin=time.monotonic()
            record=trainer.step(observer=None if oracle is None else oracle.observe)
            ttnn.synchronize_device(context.get_device());report['step_wall_seconds'].append(time.monotonic()-begin)
            report['step_timing_scope']='Complete batch-2 update: input preparation, both microbatches, gradient/state offload, clipping, optimizer and dispatch. Excludes initialization, checkpointing, fingerprinting and export; bounded samples, not steady throughput. CPU optimizer oracle overhead included when enabled.'
            report['steps'].append(record)
            if oracle is not None:
                assert oracle.record['checked_updates']==729 and oracle.record['nonzero_gradient_tensors']==729
                torch.testing.assert_close(torch.tensor(record['gradient_norm'],dtype=torch.float64),torch.tensor(oracle.norm,dtype=torch.float64),atol=1e-7,rtol=5e-6)
                report['optimizer_oracles'].append(oracle.record)
            assert record['keys']==expected_keys and len(set(expected_keys))==2
            assert record['sample_ordinals']==[2*step,2*step+1] and record['consumed_samples']==2*(step+1)
            assert record['learning_rate']==lr and record['supervised_token_counts']==[33,33]
            assert record['gradient_tensors']==729 and record['gradient_dtype']==str(ttnn.float32)
            assert len(trainer.optimizer.capture_order)==1458 and all(not p.is_grad_initialized() for p in trainer.parameters.values())
            assert len(trainer.optimizer.norm_parameters)==729
            for name,p in trainer.optimizer.norm_parameters.items():
                value=float(ttnn.to_torch(p.get_grad()).reshape(-1)[0])
                assert math.isfinite(value) and value>0,name
            record['all_729_weighted_gradients_finite_nonzero']=True
            dummy.grad=torch.zeros_like(dummy);cpu_optimizer.step();cpu_scheduler.step()
            assert trainer.optimizer.get_lr()==float(np.float32(cpu_scheduler.get_last_lr()[0]))
            state=trainer.optimizer.get_state_dict()
            assert state['lr']==trainer.optimizer.get_lr() and state['initial_lr']==trainer.optimizer.get_initial_lr()
            assert state['steps']==step+1
            assert set(state['parameter_weight_decay'])==set(trainer.parameters)
            assert all(state['parameter_weight_decay'][name]==(float(np.float32(0.01)) if name in trainer.decay_names else 0.0) for name in trainer.parameters)
            if step==0:
                progress.update('checkpoint model, optimizer, dataset cursor and scheduler')
                with os.fdopen(os.dup(checkpoint_fd),'wb') as stream:trainer.save(stream)
                report['checkpoint_bytes']=os.fstat(checkpoint_fd).st_size
                report['next_batch_after_step1']=trainer.data.indices(2)
            progress.update(f'completed real VQ batch update {step+1}')
        report['fingerprint']=fingerprint(trainer.optimizer,progress)
        assert len(report['fingerprint']['tensors'])==2916
        report['final_data_state']=trainer.data.state_dict();report['final_scheduler_state']=trainer.scheduler.state_dict()
        if resume:
            assert report['fingerprint']==parent['fingerprint']
            assert report['steps']==[parent['steps'][1]]
            assert report['final_data_state']==parent['final_data_state']
            assert report['final_scheduler_state']==parent['final_scheduler_state']
            report['fresh_process_resume_exact']=True;report['functional_shard_training_passed']=True
            report['passed']=report.get('independent_global_gradient_validation_passed',False)
        else:
            assert len({key for record in report['steps'] for key in record['keys']})==4
            progress.update('exporting all 729 actual updated original-layout tensors')
            weights=trainer.export_checkpoint();assert len(weights)==729
            for name,value in weights.items():
                digest=hashlib.sha256(memoryview(value.contiguous().view(torch.uint8).numpy())).hexdigest()
                assert digest==report['fingerprint']['tensors']['model:'+name]['sha256'],name
            target=root/'weights.pt';temporary=root/'weights.pt.tmp'
            with temporary.open('wb') as stream:
                torch.save(weights,stream);stream.flush();os.fsync(stream.fileno())
            os.replace(temporary,target)
            directory=os.open(root,os.O_RDONLY|os.O_DIRECTORY);os.fsync(directory);os.close(directory)
            report['trained_export']={'path':str(target),'bytes':target.stat().st_size,
                'sha256':hashlib.file_digest(target.open('rb'),'sha256').hexdigest(),
                'all_729_original_layout_parameter_fingerprints_exact':True,
                'fsync_file':True,'fsync_directory':True,'atomic_replace':True}
        report['execution_completed']=True
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        progress.update('device logically closed; process exit releases UMD descriptors')
    print(json.dumps({k:v for k,v in report.items() if k not in ['fingerprint','source_sha256']},indent=2))
