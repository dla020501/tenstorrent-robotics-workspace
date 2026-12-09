"""Actual first batch of the historical CPU recipe on PCI5, fixed CPU features.

This isolates expert training arithmetic. It is not end-to-end NPU training:
the Qwen cache is deliberately identical to CPU. Batch16 is decomposed into
independent samples with loss seeds divided by32; linear weight/bias gradients
are rounded only after each group of16, before FP32 parameter accumulation.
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
from tenstorrent.autocast_fm import AutocastFMExpert
from tenstorrent.checkpoint_layout import from_ttml_layout
from tenstorrent.clip_grad import Fp32ClipGradNorm
from tenstorrent.gradient_accum import Fp32GradientAccumulator
from tenstorrent.verify_fusion_device import device_handles


class BatchLoss(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,loss):
        return ttnn.multiply(loss.get_value(ttml.autograd.PreferredPrecision.NATIVE),1/32)

    @staticmethod
    def backward(ctx,dy): return ttnn.multiply(dy,1/32)


def stage_record(record,noise,time,device):
    state=ttml.autograd.Tensor.from_numpy(record['states'].float().reshape(1,1,1,20).numpy(),ttnn.TILE_LAYOUT,ttnn.float32)
    target=ttml.autograd.Tensor.from_numpy(record['normalized'].float().reshape(1,1,24,20).numpy(),ttnn.TILE_LAYOUT,ttnn.float32)
    native_noise=ttml.autograd.Tensor.from_numpy(noise.reshape(1,1,24,20).numpy(),ttnn.TILE_LAYOUT,ttnn.float32)
    length=record['mask'].shape[-1];padded=(length+31)//32*32
    cache=[tuple(ttml.autograd.Tensor.from_numpy(torch.nn.functional.pad(value.float(),(0,0,0,padded-length)).numpy(),
        ttnn.TILE_LAYOUT,ttnn.bfloat16) for value in pair) for pair in record['cache']]
    mask=torch.nn.functional.pad(record['mask'].float(),(0,padded-length)).reshape(1,1,1,padded).expand(1,1,32,padded).contiguous()
    mask=ttml.autograd.Tensor.from_numpy(mask.numpy(),ttnn.TILE_LAYOUT,ttnn.float32)
    for value in [state,target,native_noise,mask,*[v for pair in cache for v in pair]]: value.set_requires_grad(False)
    timestep=ttnn.from_torch(time.reshape(1,1,1,1),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
    return state,target,native_noise,timestep,cache,mask


def finish_sum(accumulator):
    accumulator.dispatch(list(accumulator.sums.values()),2,1.)
    for name,param in accumulator.parameters.items():param.set_grad(accumulator.sums[name])
    accumulator.finished=True


def main():
    torch.set_num_threads(8)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/matched_reactive_training_20261116')
    prior=root.parent/'cpu_reactive_teacher_20261108'
    result=root/'native_first_step.json';assert not result.exists()
    reference=torch.load(root/'cpu_first_step.pt',weights_only=True,mmap=True)
    inputs=torch.load(root/'historical_training_inputs.pt',weights_only=True,mmap=True)
    rows=torch.load(prior/'corrected_cpu_features.pt',weights_only=True,mmap=True)['train']
    initial=torch.load(reference['initial_weights'],weights_only=True,mmap=True,map_location='cpu')
    report={'scope':__doc__,'completed':False,'stage':'opening PCI5','micro_samples':[],
        'source_sha256':{str(path):hashlib.file_digest(path.open('rb'),'sha256').hexdigest() for path in
            [Path(__file__),Path('tenstorrent/autocast_fm.py'),Path('tenstorrent/kernels/resident_program_compute.cpp')]}}
    result.write_text(json.dumps(report,indent=2)+'\n')
    assert not device_handles()
    context=ttml.autograd.AutoContext.get_instance();context.open_device([1,1],[0]);assert device_handles()==[5]
    device=context.get_device();model=AutocastFMExpert(reference['config'],initial)
    parameters=ttml.NamedParameters()
    for name in reference['gradients']:parameters[name]=model.parameters[name]
    optimizer=ttml.optimizers.AdamWFullPrecision(parameters,
        ttml.optimizers.AdamWFullPrecisionConfig.make(lr=3e-7,beta1=.9,beta2=.999,epsilon=1e-8,weight_decay=.01))
    micro=Fp32GradientAccumulator(parameters);total=Fp32GradientAccumulator(parameters)
    total.reset()
    for group in range(2):
        micro.reset()
        for offset in range(16):
            sample=group*16+offset;begin=time.monotonic()
            optimizer.zero_grad();context.reset_graph()
            index=int(inputs['indices'][0,sample]);record=rows[index]
            args=stage_record(record,inputs['noise'][0,sample],inputs['timestep'][0,sample],device)
            report['stage']=f'forward sample{sample+1}/32';result.write_text(json.dumps(report,indent=2)+'\n')
            loss=model.loss(*args)
            scalar=float(loss.to_numpy(ttnn.float32,precision=ttml.autograd.PreferredPrecision.NATIVE).reshape(-1)[0])
            report['stage']=f'backward sample{sample+1}/32';result.write_text(json.dumps(report,indent=2)+'\n')
            BatchLoss.apply(loss).backward(False)
            assert all(p.is_grad_initialized() for p in parameters.values())
            micro.add();ttnn.synchronize_device(device)
            report['micro_samples'].append({'sample':sample,'key':record['key'],'loss':scalar,'seconds':time.monotonic()-begin})
            print(json.dumps(report['micro_samples'][-1]),flush=True)
            result.write_text(json.dumps(report,indent=2)+'\n')
            context.reset_graph();model.trace.clear()
        finish_sum(micro)
        for name,p in parameters.items():
            if name in model.linear_gradient_names:
                p.set_grad(ttnn.typecast(ttnn.typecast(p.get_grad(),ttnn.bfloat16),ttnn.float32))
        total.add()
    finish_sum(total)
    report.update(stage='comparing all250 gradients',loss=sum(row['loss'] for row in report['micro_samples'])/32,
                  gradient_errors={})
    actual_gradients={}
    for name,expected in reference['gradients'].items():
        actual=from_ttml_layout(name,ttnn.to_torch(parameters[name].get_grad()),model.original_shapes[name],model.kv_heads,model.head_dim)
        assert torch.isfinite(actual).all();actual_gradients[name]=actual
        a,b=actual.double().flatten(),expected.double().flatten()
        report['gradient_errors'][name]={'nrmse':float((a-b).norm()/b.norm().clamp_min(1e-30)),
            'cosine':float((a@b)/(a.norm()*b.norm()).clamp_min(1e-30)),
            'max_abs':float((a-b).abs().max())}
    report['gradient_norm']=float(ttnn.to_torch(Fp32ClipGradNorm(parameters,1.)()).reshape(-1)[0])
    optimizer.step();after=model.export_checkpoint()
    report['max_abs_parameter_difference']=max(float((after[name]-reference['after'][name]).abs().max()) for name in parameters)
    report.update(completed=True,stage='completed',actual_optimizer_updates=1,
        gradient_gate_failures=[name for name,row in report['gradient_errors'].items() if row['nrmse']>1e-3])
    torch.save({'after':after,'gradients':actual_gradients},root/'native_first_step.pt')
    context.reset_graph();ttml.close_device_mesh()
    result.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({key:value for key,value in report.items() if key not in ['gradient_errors','micro_samples']},indent=2),flush=True)


if __name__=='__main__':main()
