"""250-update NPU FM training control matching the CPU-successful prefix.

Same public initialization, sample order, exact historical noise/timesteps,
batch32, AdamW3e-5/warmup100/clip1, FP32 parameters and BF16 autocast boundaries.
Frozen CPU Qwen features deliberately isolate trainable-expert hardware. This
is not a full native-conditioner training run. Batch16 is decomposed with
FP32 linear-gradient sums rounded at the original microbatch boundaries.
Native mathematical SDPA differs from CPU Flash; the strict gradient gate
failed and remains failed. Rollouts are diagnostic, not backend certification.
Checkpoint250 is fixed in advance from the CPU comparator, not selected by
NPU rollout results. The original CPU run's1000-update selection is not rerun.
"""
import hashlib
import json
import os
import time
from datetime import datetime,timezone
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'
os.environ.pop('TT_METAL_WATCHER',None)

import torch
import ttnn
import ttml
import ttml.checkpointing as checkpointing
from experiments.audit_native_reactive_autocast import BatchLoss,stage_record,finish_sum
from tenstorrent.autocast_fm import AutocastFMExpert
from tenstorrent.clip_grad import Fp32ClipGradNorm
from tenstorrent.gradient_accum import Fp32GradientAccumulator
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(8)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/matched_reactive_training_20261116')
    prior=root.parent/'cpu_reactive_teacher_20261108'
    result=root/'training.json';assert not result.exists()
    cpu=json.loads((root/'cpu_precision.json').read_text())
    qualification=json.loads((root/'native_first_step.json').read_text())
    assert cpu['completed'] and cpu['first_loss_matches'] and cpu['historical_final_rng_matches']
    assert qualification['completed'] and qualification['actual_optimizer_updates']==1
    reference=torch.load(root/'cpu_first_step.pt',weights_only=True,mmap=True)
    inputs=torch.load(root/'historical_training_inputs.pt',weights_only=True,mmap=True)
    rows=torch.load(prior/'corrected_cpu_features.pt',weights_only=True,mmap=True)['train']
    weights=torch.load(reference['initial_weights'],weights_only=True,mmap=True,map_location='cpu')
    paths=[Path(__file__),Path('experiments/audit_native_reactive_autocast.py'),Path('tenstorrent/autocast_fm.py'),
        Path('tenstorrent/resident_program.py'),Path('tenstorrent/gradient_accum.py'),Path('tenstorrent/clip_grad.py'),
        Path('tenstorrent/ttml_ops.py'),*Path('tenstorrent/kernels').glob('resident_program*')]
    source_hashes={str(path):hashlib.file_digest(path.open('rb'),'sha256').hexdigest() for path in paths}
    report={'scope':__doc__,'completed':False,'stage':'opening PCI5','planned_updates':250,
        'actual_optimizer_updates':0,'updates':[],'registered_utc':datetime.now(timezone.utc).isoformat(),
        'training_device':'NPU PCI5','frozen_feature_source':'unchanged successful CPU Qwen cache',
        'initial_weights_sha256':cpu['initial_weights_sha256'],'cpu_comparison_weights':str(prior/'weights_step_000250.pt'),
        'same_historical_randomness_and_indices':True,'batch_size':32,'cpu_microbatch_size':16,
        'native_execution':'sequential batch-one with16-sample parameter-gradient rounding boundaries',
        'optimizer':{'lr':3e-5,'warmup':100,'betas':[.9,.999],'eps':1e-8,'weight_decay':.01,'clip':1.},
        'strict_gradient_gate_passed':False,'strict_gradient_gate_failed_tensors':len(qualification['gradient_gate_failures']),
        'rollout_seeds':[41,53,67,1201,1213,1217,1223,1229],
        'source_sha256':source_hashes}
    (root/'training_registration.json').write_text(json.dumps(report,indent=2)+'\n')
    result.write_text(json.dumps(report,indent=2)+'\n')
    assert not device_handles();context=ttml.autograd.AutoContext.get_instance();context.open_device([1,1],[0]);assert device_handles()==[5]
    device=context.get_device();model=AutocastFMExpert(reference['config'],weights)
    parameters=ttml.NamedParameters()
    for name in reference['gradients']:parameters[name]=model.parameters[name]
    optimizer=ttml.optimizers.AdamWFullPrecision(parameters,
        ttml.optimizers.AdamWFullPrecisionConfig.make(lr=3e-7,beta1=.9,beta2=.999,epsilon=1e-8,weight_decay=.01))
    micro=Fp32GradientAccumulator(parameters);total=Fp32GradientAccumulator(parameters)
    clip=Fp32ClipGradNorm(parameters,1.)
    historical=json.loads((prior/'training.json').read_text())['updates']
    for step in range(250):
        begin=time.monotonic();total.reset();losses=[]
        optimizer.set_lr(3e-5*min((step+1)/100,1.))
        for group in range(2):
            micro.reset()
            for offset in range(16):
                ordinal=group*16+offset;optimizer.zero_grad();context.reset_graph()
                record=rows[int(inputs['indices'][step,ordinal])]
                args=stage_record(record,inputs['noise'][step,ordinal],inputs['timestep'][step,ordinal],device)
                report['stage']=f'NPU update{step+1}/250 sample{ordinal+1}/32'
                result.write_text(json.dumps(report,indent=2)+'\n')
                loss=model.loss(*args)
                value=float(loss.to_numpy(ttnn.float32,precision=ttml.autograd.PreferredPrecision.NATIVE).reshape(-1)[0])
                assert torch.isfinite(torch.tensor(value));losses.append(value)
                if step==1 and ordinal==0:
                    cached_prediction=model.trace['prediction'].to_numpy(ttnn.float32,precision=ttml.autograd.PreferredPrecision.NATIVE).copy()
                    BatchLoss.apply(loss).backward(False)
                    plans=model.autocast_plans;model.autocast_plans={}
                    model.loss(*args)
                    fresh_prediction=model.trace['prediction'].to_numpy(ttnn.float32,precision=ttml.autograd.PreferredPrecision.NATIVE)
                    assert (cached_prediction==fresh_prediction).all(),'Cached plan must use updated live weights'
                    report['cached_plan_after_weight_update_matches_fresh_bitwise']=True
                    model.autocast_plans=plans
                else:BatchLoss.apply(loss).backward(False)
                assert all(p.is_grad_initialized() for p in parameters.values())
                micro.add();context.reset_graph();model.trace.clear()
            finish_sum(micro)
            for name,p in parameters.items():
                if name in model.linear_gradient_names:p.set_grad(ttnn.typecast(ttnn.typecast(p.get_grad(),ttnn.bfloat16),ttnn.float32))
            total.add()
        finish_sum(total);norm=float(ttnn.to_torch(clip()).reshape(-1)[0]);assert torch.isfinite(torch.tensor(norm))
        optimizer.step();ttnn.synchronize_device(device)
        if step==0:
            qualified=torch.load(root/'native_first_step.pt',weights_only=True,mmap=True)['after']
            first=model.export_checkpoint()
            assert all(torch.equal(value,qualified[name]) for name,value in first.items())
            report['first_update_all292_tensors_equal_to_audited_native_step']=True
        record={'step':step+1,'loss':sum(losses)/32,'cpu_same_step_loss':historical[step]['flow_loss'],
            'gradient_norm':norm,'learning_rate':optimizer.get_lr(),'seconds':time.monotonic()-begin,
            'seen_frames':32*(step+1)}
        report['updates'].append(record);report['actual_optimizer_updates']=step+1
        result.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(record),flush=True)
        if (step+1)%50==0:
            checkpointing.save_checkpoint(str(root/f'native_step{step+1:06d}.checkpoint'),
                model_params=model.parameters,optimizer=optimizer,header={'updates':step+1,'registration':str(root/'training_registration.json')})
            torch.save(model.export_checkpoint(),root/f'native_step{step+1:06d}_weights.pt')
    assert all(hashlib.file_digest(Path(path).open('rb'),'sha256').hexdigest()==digest for path,digest in source_hashes.items())
    report.update(completed=True,stage='250 actual native optimizer updates complete; rollout pending',
        all_declared_sources_unchanged=True,finished_utc=datetime.now(timezone.utc).isoformat())
    context.reset_graph();ttml.close_device_mesh()
    result.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
