"""Matched production/fused complete-layer timing with Watcher disabled."""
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
from tenstorrent.bilateral_qwen_language import FusedBilateralQwenLanguage
from tenstorrent.staged_bilateral_qwen_language import StagedBilateralQwenLanguage
from tenstorrent.weight_gradient_bilateral_qwen_language import WeightGradientBilateralQwenLanguage
from tenstorrent.ttml_qwen_language import TTMLQwenLanguage
from tenstorrent.verify_fusion_device import device_handles


def main(staged=False,weight_gradient_only=False):
    assert not (staged and weight_gradient_only)
    torch.set_num_threads(4)
    base=Path('/data/s2/minseok/rdt2-assets');source=base/'rdt2_vq'
    root=base/'evidence'/('bilateral_weight_gradient_decoder_timing' if weight_gradient_only else 'bilateral_staged_decoder_timing' if staged else 'bilateral_fused_decoder_timing');root.mkdir(exist_ok=True)
    qualified_root='bilateral_weight_gradient_decoder_device' if weight_gradient_only else 'bilateral_staged_decoder_device' if staged else 'bilateral_fused_decoder_device'
    qualified=json.loads((base/'evidence'/qualified_root/'result.json').read_text());assert qualified['passed']
    paths=[Path(__file__)]
    sources={**qualified['source_sha256'],**{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths}}
    for n,h in sources.items():assert hashlib.file_digest(open(n,'rb'),'sha256').hexdigest()==h,n
    config=Qwen2_5_VLConfig.from_pretrained(source,local_files_only=True)
    data=torch.load(base/'evidence/qwen_language_block_fp32_reference/evidence.pt',weights_only=True,mmap=True)
    index=json.loads((source/'model.safetensors.index.json').read_text())['weight_map'];weights={}
    for shard in sorted({v for k,v in index.items() if k.startswith('model.layers.0.')}):
        with safe_open(source/shard,framework='pt',device='cpu') as stream:
            for name in stream.keys():
                if name.startswith('model.layers.0.'):weights[name]=stream.get_tensor(name)
    report={'passed':False,'pid':os.getpid(),'scope':__doc__,'restricted_pci_device':5,'watcher_enabled':False,
        'source_sha256':sources,'samples':{'production':[],'fused':[]},'warmup_iterations_per_backend':1,'recorded_iterations_per_backend':3,
        'timing_scope':'Warm synchronized complete decoder layer forward/backward including dispatch; excludes staging,cleanup,CPU comparisons,gradient offload and optimizer.',
        'full_model_speedup_qualified':False,'stage':'opening device'}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        assert device_handles()==[5];device=context.get_device();models={}
        for name,implementation in [('production',TTMLQwenLanguage),('fused',WeightGradientBilateralQwenLanguage if weight_gradient_only else StagedBilateralQwenLanguage if staged else FusedBilateralQwenLanguage)]:
            model=implementation(config,weights,compute_dtype=ttnn.float32)
            _,rotations,mask,_,_=model.prepare_inputs(data['metadata']);models[name]=(model,rotations,mask)
        x=ttml.autograd.Tensor.from_numpy(data['input'].reshape(1,1,416,3584).numpy(),ttnn.TILE_LAYOUT,ttnn.float32);x.set_requires_grad(True)
        seed=ttnn.from_torch(data['seed'].reshape(1,1,416,3584),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
        empty=ttml.autograd.create_tensor().get_grad()
        for repeat in range(4):
            for name in (['production','fused'] if repeat%2==0 else ['fused','production']):
                model,rotations,mask=models[name];context.reset_graph();x.set_grad(empty)
                for parameter in model.parameters.values():parameter.set_grad(empty)
                ttnn.synchronize_device(device);begin=time.monotonic()
                y=model.block(x,None,0,rotations,mask,False);y.set_grad(seed);y.backward(False)
                ttnn.synchronize_device(device);elapsed=time.monotonic()-begin
                if repeat:report['samples'][name].append(elapsed)
                report['stage']=f'{name} iteration {repeat}';result.write_text(json.dumps(report,indent=2));del y
        report['median_seconds']={name:sorted(v)[1] for name,v in report['samples'].items()}
        report['median_speedup']=report['median_seconds']['production']/report['median_seconds']['fused']
        report.update(passed=True,stage='matched complete-layer timing complete')
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='source_sha256'},indent=2),flush=True)


if __name__=='__main__':main()
