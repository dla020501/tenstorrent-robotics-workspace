"""Matched complete FP32 vision forward/backward, before/after projection fusion."""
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
from safetensors import safe_open
from transformers import Qwen2_5_VLConfig
from tenstorrent.ttml_qwen_vision import TTMLQwenVision
from tenstorrent.staged_vision import StagedQwenVision
from tenstorrent.verify_fusion_device import device_handles


def error(actual,expected):
    a,b=actual.double().reshape(-1),expected.double().reshape(-1)
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    return {'nrmse':float((a-b).norm()/b.norm().clamp_min(1e-30)),
        'cosine':float((a@b)/(a.norm()*b.norm()).clamp_min(1e-30))}


def main():
    torch.set_num_threads(4)
    base=Path('/data/s2/minseok/rdt2-assets');source=base/'rdt2_vq';evidence=base/'evidence'
    root=evidence/'qwen_vision_staged_timing';root.mkdir(exist_ok=True)
    qualified=json.loads((evidence/'qwen_vision_staged_fp32/result.json').read_text());assert qualified['passed']
    production=json.loads((evidence/'vq_global_mlp_weight_gradient_production_device/result.json').read_text());assert production['passed']
    sources={**production['source_sha256'],**qualified['source_sha256'],
        str(Path(__file__)):hashlib.file_digest(Path(__file__).open('rb'),'sha256').hexdigest()}
    for name,digest in sources.items():assert hashlib.file_digest(open(name,'rb'),'sha256').hexdigest()==digest,name
    reference=evidence/'qwen_vision_reference_fp32';cpu=json.loads((reference/'result.json').read_text());assert cpu['passed']
    assert hashlib.file_digest((reference/'evidence.pt').open('rb'),'sha256').hexdigest()==cpu['evidence_sha256']
    data=torch.load(reference/'evidence.pt',weights_only=True,mmap=True)
    config=Qwen2_5_VLConfig.from_pretrained(source,local_files_only=True).vision_config
    index=json.loads((source/'model.safetensors.index.json').read_text())['weight_map'];weights={}
    for shard in sorted({v for k,v in index.items() if k.startswith('visual.')}):
        with safe_open(source/shard,framework='pt',device='cpu') as stream:
            for name in stream.keys():
                if name.startswith('visual.'):weights[name.removeprefix('visual.')]=stream.get_tensor(name)
    report={'passed':False,'scope':__doc__,'pid':os.getpid(),'restricted_pci_device':5,'watcher_enabled':False,
        'source_sha256':sources,'cpu_reference_evidence_sha256':cpu['evidence_sha256'],
        'samples':{'production':[],'staged':[]},'warmup_iterations_per_backend':1,'recorded_iterations_per_backend':3,
        'timing_scope':'Warm synchronized complete32-block vision forward/backward, including checkpoint recomputation and dispatch. Excludes staging, graph/gradient cleanup, CPU comparisons, offload and optimizer.',
        'whole_training_speedup_qualified':False,'stage':'opening device'}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        assert device_handles()==[5];device=context.get_device();models={}
        for name,implementation in [('production',TTMLQwenVision),('staged',StagedQwenVision)]:
            model=implementation(config,weights,dtype=ttnn.float32)
            models[name]=(model,model.prepare_inputs(data['pixel_values'],data))
        seed=ttnn.from_torch(data['seed'].reshape(1,1,*data['seed'].shape),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
        empty=ttml.autograd.create_tensor().get_grad()
        for repeat in range(4):
            for name in (['production','staged'] if repeat%2==0 else ['staged','production']):
                model,inputs=models[name];context.reset_graph();inputs[0].set_grad(empty)
                for parameter in model.parameters.values():parameter.set_grad(empty)
                ttnn.synchronize_device(device);begin=time.monotonic()
                output=model.forward(*inputs);output.set_grad(seed);output.backward(False)
                ttnn.synchronize_device(device);elapsed=time.monotonic()-begin
                if repeat==0 and name=='production':
                    baseline={'forward':error(ttnn.to_torch(output.get_value(ttml.autograd.PreferredPrecision.NATIVE)),data['expected']),
                        'parameter_gradients':{n:error(ttnn.to_torch(p.get_grad()),data['gradients'][n]) for n,p in model.parameters.items()}}
                    pixels=ttnn.to_torch(inputs[0].get_grad()).reshape(-1,data['pixel_values'].shape[-1])[:data['pixel_values'].shape[0]]
                    pixels=pixels.reshape(-1,4,pixels.shape[-1])[torch.argsort(data['window_index'])].reshape_as(data['pixel_grad'])
                    baseline['pixel_gradient']=error(pixels,data['pixel_grad']);report['baseline_independent_cpu_gates']=baseline
                    result.write_text(json.dumps(report,indent=2))
                    assert len(baseline['parameter_gradients'])==390 and baseline['forward']['nrmse']<=1e-4 and baseline['pixel_gradient']['nrmse']<=1e-3
                    assert all(e['nrmse']<=1e-3 and e['cosine']>=0.999999 for e in baseline['parameter_gradients'].values())
                if repeat:report['samples'][name].append(elapsed)
                report['stage']=f'{name} iteration {repeat}';result.write_text(json.dumps(report,indent=2));del output
        report['median_seconds']={name:sorted(v)[1] for name,v in report['samples'].items()}
        report['median_speedup']=report['median_seconds']['production']/report['median_seconds']['staged']
        report.update(passed=True,stage='matched complete vision timing complete')
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='source_sha256'},indent=2),flush=True)


if __name__=='__main__':main()
