"""Matched previous bilateral and actual staged-MLP-dW production FWD/BWD."""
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
from tenstorrent.ttml_qwen_language import TTMLQwenLanguage
from tenstorrent.split_qwen_language import HighProductQwenLanguage
from tenstorrent.verify_fusion_device import device_handles
from tenstorrent.verify_language_block_fp32_device import error


def main():
    torch.set_num_threads(4)
    base=Path('/data/s2/minseok/rdt2-assets');source=base/'rdt2_vq'
    root=base/'evidence/mlp_weight_gradient_production_decoder_timing';root.mkdir(exist_ok=True)
    qualified=json.loads((base/'evidence/vq_global_mlp_weight_gradient_production_device/result.json').read_text());assert qualified['passed']
    old=json.loads((base/'evidence/vq_global_bilateral_production_device/result.json').read_text());assert old['passed']
    baseline_class=json.loads((base/'evidence/vq_global_bilateral_product_device/result.json').read_text());assert baseline_class['passed']
    for name,digest in qualified['source_sha256'].items():assert hashlib.file_digest(open(name,'rb'),'sha256').hexdigest()==digest,name
    for name in ['vision_fp32.py','split_high_product.py']:
        path='tenstorrent/'+name
        assert hashlib.file_digest(open(path,'rb'),'sha256').hexdigest()==old['source_sha256'][path],path
    path='tenstorrent/split_qwen_language.py'
    assert hashlib.file_digest(open(path,'rb'),'sha256').hexdigest()==baseline_class['source_sha256'][path]
    config=Qwen2_5_VLConfig.from_pretrained(source,local_files_only=True)
    data=torch.load(base/'evidence/qwen_language_block_fp32_reference/evidence.pt',weights_only=True,mmap=True)
    index=json.loads((source/'model.safetensors.index.json').read_text())['weight_map'];weights={}
    for shard in sorted({v for k,v in index.items() if k.startswith('model.layers.0.')}):
        with safe_open(source/shard,framework='pt',device='cpu') as stream:
            for name in stream.keys():
                if name.startswith('model.layers.0.'):weights[name]=stream.get_tensor(name)
    paths=[Path(__file__),Path('tenstorrent/split_qwen_language.py'),Path('tenstorrent/split_matmul.py'),Path('tenstorrent/split_high_product.py'),Path('tenstorrent/matrix_linear.py')]
    report={'passed':False,'pid':os.getpid(),'scope':__doc__,'restricted_pci_device':5,'watcher_enabled':False,
        'timing_scope':'Synchronized decoder forward/backward including Python/autograd dispatch; excludes staging, graph/gradient cleanup and CPU comparisons.',
        'source_sha256':{**qualified['source_sha256'],**{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths}},
        'samples':{'previous_bilateral':[],'production_mlp_weight_gradient':[]},'warmup_iterations_per_backend':1,'recorded_iterations_per_backend':3,
        'full_model_speedup_qualified':False}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        assert device_handles()==[5];device=context.get_device();models={}
        for name,implementation in [('previous_bilateral',HighProductQwenLanguage),('production_mlp_weight_gradient',TTMLQwenLanguage)]:
            model=implementation(config,weights,compute_dtype=ttnn.float32)
            _,rotations,mask,_,_=model.prepare_inputs(data['metadata'])
            models[name]=(model,rotations,mask)
        x=ttml.autograd.Tensor.from_numpy(data['input'].reshape(1,1,416,3584).numpy(),ttnn.TILE_LAYOUT,ttnn.float32);x.set_requires_grad(True)
        seed=ttnn.from_torch(data['seed'].reshape(1,1,416,3584),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
        empty=ttml.autograd.create_tensor().get_grad()
        for iteration in range(4):
            for name in (['previous_bilateral','production_mlp_weight_gradient'] if iteration%2==0 else ['production_mlp_weight_gradient','previous_bilateral']):
                model,rotations,mask=models[name]
                context.reset_graph();x.set_grad(empty)
                for parameter in model.parameters.values():parameter.set_grad(empty)
                ttnn.synchronize_device(device);begin=time.monotonic()
                y=model.block(x,None,0,rotations,mask,False);y.set_grad(seed);y.backward(False)
                ttnn.synchronize_device(device);seconds=time.monotonic()-begin
                if iteration==0 and name=='previous_bilateral':
                    baseline={'forward':error(ttnn.to_torch(y.get_value(ttml.autograd.PreferredPrecision.NATIVE)),data['expected']),
                        'input_gradient':error(ttnn.to_torch(x.get_grad()),data['input_grad']),
                        'parameter_gradients':{n:error(ttnn.to_torch(p.get_grad()),data['gradients'][n]) for n,p in model.parameters.items()}}
                    report['baseline_independent_cpu_layer_gates']=baseline
                    assert baseline['forward']['nrmse']<=1e-4 and baseline['input_gradient']['nrmse']<=1e-3
                    assert all(e['nrmse']<=1e-3 and e['cosine']>=0.999999 for e in baseline['parameter_gradients'].values())
                if iteration:report['samples'][name].append(seconds)
                report['stage']=f'{name} iteration {iteration}';result.write_text(json.dumps(report,indent=2))
                del y
        report['median_seconds']={name:sorted(values)[1] for name,values in report['samples'].items()}
        report['median_speedup']=report['median_seconds']['previous_bilateral']/report['median_seconds']['production_mlp_weight_gradient']
        report['passed']=True;report['stage']='complete'
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='source_sha256'},indent=2),flush=True)


if __name__=='__main__':main()
