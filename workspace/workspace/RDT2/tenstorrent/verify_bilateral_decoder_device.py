"""Complete original decoder-layer VJPs and matched warm fused-product timing.

Production is unchanged. Full-model correctness, update/restart and complete
training throughput are separate gates, even when this layer passes.
"""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'
os.environ['TT_METAL_WATCHER']='1'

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
from tenstorrent.verify_language_block_fp32_device import error


def main(staged=False,weight_gradient_only=False):
    assert not (staged and weight_gradient_only)
    torch.set_num_threads(4)
    base=Path('/data/s2/minseok/rdt2-assets');source=base/'rdt2_vq'
    root=base/'evidence'/('bilateral_weight_gradient_decoder_device' if weight_gradient_only else 'bilateral_staged_decoder_device' if staged else 'bilateral_fused_decoder_device');root.mkdir(exist_ok=True)
    qualified=json.loads((base/'evidence/vq_global_bilateral_production_device/result.json').read_text());assert qualified['passed']
    backend='staged_bilateral_matmul' if staged or weight_gradient_only else 'bilateral_matmul'
    paths=[Path(__file__),Path('tenstorrent/bilateral_qwen_language.py'),Path('tenstorrent')/(backend+'.py'),
        *sorted((Path('tenstorrent/kernels')/backend).glob('*.cpp'))]
    if staged:paths.append(Path('tenstorrent/staged_bilateral_qwen_language.py'))
    if weight_gradient_only:paths.append(Path('tenstorrent/weight_gradient_bilateral_qwen_language.py'))
    sources={**qualified['source_sha256'],**{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths}}
    for n,h in sources.items():assert hashlib.file_digest(open(n,'rb'),'sha256').hexdigest()==h,n
    config=Qwen2_5_VLConfig.from_pretrained(source,local_files_only=True)
    index=json.loads((source/'model.safetensors.index.json').read_text())['weight_map'];weights={}
    for shard in sorted({v for k,v in index.items() if k.startswith('model.layers.0.')}):
        with safe_open(source/shard,framework='pt',device='cpu') as stream:
            for name in stream.keys():
                if name.startswith('model.layers.0.'):weights[name]=stream.get_tensor(name)
    data=torch.load(base/'evidence/qwen_language_block_fp32_reference/evidence.pt',weights_only=True,mmap=True)
    report={'passed':False,'pid':os.getpid(),'scope':__doc__,'restricted_pci_device':5,'source_sha256':sources,
        'thresholds':{'forward_nrmse':1e-4,'gradient_nrmse':1e-3,'gradient_cosine':0.999999},
        'samples':{'production':[],'fused':[]},'production_backend_changed':False,'full_model_speedup_qualified':False,
        'timing_scope':'Three interleaved warm synchronized whole-layer forward/backward samples including dispatch; excludes staging,cleanup,CPU comparisons,gradient offload and optimizer.',
        'stage':'opening device'}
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
        model,rotations,mask=models['fused'];report['stage']='complete original decoder forward/VJPs';result.write_text(json.dumps(report,indent=2))
        y=model.block(x,None,0,rotations,mask,False)
        report['forward']=error(ttnn.to_torch(y.get_value(ttml.autograd.PreferredPrecision.NATIVE)),data['expected'])
        y.set_grad(seed);y.backward(False)
        report['input_gradient']=error(ttnn.to_torch(x.get_grad()),data['input_grad'])
        report['gradient_errors']={name:error(ttnn.to_torch(p.get_grad()),data['gradients'][name]) for name,p in model.parameters.items()}
        result.write_text(json.dumps(report,indent=2))
        assert report['forward']['nrmse']<=1e-4 and report['input_gradient']['nrmse']<=1e-3 and all(
            e['nrmse']<=1e-3 and e['cosine']>=0.999999 for e in report['gradient_errors'].values()),report['gradient_errors']
        report['complete_original_decoder_gates_passed']=True;del y
        empty=ttml.autograd.create_tensor().get_grad()
        for repeat in range(4):
            for name in (['production','fused'] if repeat%2==0 else ['fused','production']):
                model,rotations,mask=models[name];context.reset_graph();x.set_grad(empty)
                for parameter in model.parameters.values():parameter.set_grad(empty)
                ttnn.synchronize_device(device);begin=time.monotonic()
                y=model.block(x,None,0,rotations,mask,False);y.set_grad(seed);y.backward(False)
                ttnn.synchronize_device(device);elapsed=time.monotonic()-begin
                if repeat:report['samples'][name].append(elapsed)
                report['stage']=f'{name} warm iteration {repeat}';result.write_text(json.dumps(report,indent=2));del y
        report['median_seconds']={name:sorted(v)[1] for name,v in report['samples'].items()}
        report['median_speedup']=report['median_seconds']['production']/report['median_seconds']['fused']
        report.update(passed=True,stage='complete original decoder gates and bounded matched timing passed')
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='source_sha256'},indent=2),flush=True)


if __name__=='__main__':main()
