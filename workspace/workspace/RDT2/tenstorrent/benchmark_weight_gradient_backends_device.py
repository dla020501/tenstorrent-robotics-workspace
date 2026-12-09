"""Matched old six-matmul vs current fused decoder FWD/BWD on only PCI 5."""
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'

import torch
import ttnn
import ttml
from safetensors import safe_open
from transformers import Qwen2_5_VLConfig
import tenstorrent.ttml_qwen_language as language_module
from tenstorrent.ttml_qwen_language import TTMLQwenLanguage
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    base=Path('/data/s2/minseok/rdt2-assets');source=base/'rdt2_vq'
    root=base/'evidence/weight_gradient_backend_layer_timing_blocked';root.mkdir(exist_ok=True)
    qualified=json.loads((base/'evidence/vq_global_fused_weight_gradient_production_device/result.json').read_text());assert qualified['passed']
    old=json.loads((base/'evidence/vq_global_matrix_weight_gradient_production_device/result.json').read_text());assert old['passed']
    snapshot=base/'evidence/vq_matrix_weight_gradient_shard_training_device/pre_fused_wiring/vision_fp32.py'
    assert hashlib.sha256(snapshot.read_bytes()).hexdigest()==old['source_sha256']['tenstorrent/vision_fp32.py']
    spec=importlib.util.spec_from_file_location('qualified_six_matmul_vision',snapshot)
    baseline=importlib.util.module_from_spec(spec);spec.loader.exec_module(baseline)
    original=language_module.MatrixWeightGradient
    implementations={'six_matmuls':baseline.MatrixWeightGradient,'fused':original}
    config=Qwen2_5_VLConfig.from_pretrained(source,local_files_only=True)
    data=torch.load(base/'evidence/qwen_language_block_fp32_reference/evidence.pt',weights_only=True,mmap=True)
    index=json.loads((source/'model.safetensors.index.json').read_text())['weight_map'];weights={}
    for shard in sorted({v for k,v in index.items() if k.startswith('model.layers.0.')}):
        with safe_open(source/shard,framework='pt',device='cpu') as stream:
            for name in stream.keys():
                if name.startswith('model.layers.0.'):weights[name]=stream.get_tensor(name)
    paths=[Path(__file__),snapshot,Path('tenstorrent/fused_weight_gradient.py'),
        *sorted(Path('tenstorrent/kernels/matrix_weight_gradient').glob('*.cpp'))]
    report={'passed':False,'pid':os.getpid(),'scope':__doc__,'restricted_pci_device':5,
        'timing_scope':'Synchronized decoder forward/backward including Python/autograd dispatch; excludes staging, graph/gradient cleanup, backend selection and CPU comparisons.',
        'source_sha256':{**qualified['source_sha256'],**{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths}},
        'samples':{name:[] for name in implementations},'warmups_per_backend':1,'recorded_samples_per_backend':3,
        'baseline_uses_qualified_class_snapshot':True,'fused_uses_actual_production_class':True,
        'full_model_speedup_qualified':False}
    report['qualification_scope']='Prior full-VJP qualification uses single-output tiles; this blocked kernel has local gates but full-model requalification is pending.'
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        assert device_handles()==[5];device=context.get_device();models={}
        for name in implementations:
            model=TTMLQwenLanguage(config,weights,compute_dtype=ttnn.float32)
            _,rotations,mask,_,_=model.prepare_inputs(data['metadata']);models[name]=(model,rotations,mask)
        x=ttml.autograd.Tensor.from_numpy(data['input'].reshape(1,1,416,3584).numpy(),ttnn.TILE_LAYOUT,ttnn.float32);x.set_requires_grad(True)
        seed=ttnn.from_torch(data['seed'].reshape(1,1,416,3584),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
        empty=ttml.autograd.create_tensor().get_grad()
        for iteration in range(4):
            order=['six_matmuls','fused'] if iteration%2==0 else ['fused','six_matmuls']
            for name in order:
                model,rotations,mask=models[name];language_module.MatrixWeightGradient=implementations[name]
                context.reset_graph();x.set_grad(empty)
                for parameter in model.parameters.values():parameter.set_grad(empty)
                ttnn.synchronize_device(device);begin=time.monotonic()
                y=model.block(x,None,0,rotations,mask,False);y.set_grad(seed);y.backward(False)
                ttnn.synchronize_device(device);elapsed=time.monotonic()-begin
                if iteration:report['samples'][name].append(elapsed)
                report['stage']=f'{name} iteration {iteration}';result.write_text(json.dumps(report,indent=2));del y
        report['median_seconds']={name:sorted(values)[1] for name,values in report['samples'].items()}
        report['median_speedup']=report['median_seconds']['six_matmuls']/report['median_seconds']['fused']
        report['passed']=True;report['stage']='complete'
    finally:
        language_module.MatrixWeightGradient=original
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='source_sha256'},indent=2),flush=True)


if __name__=='__main__':main()
