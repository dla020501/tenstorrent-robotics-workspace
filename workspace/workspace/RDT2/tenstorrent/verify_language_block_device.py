"""Actual first Qwen decoder layer forward/all-parameter VJP, only PCI 5.

Recorded learned inputs isolate this decoder test. This is not evidence of
an end-to-end native image-to-action or full-language training execution.
"""
import hashlib
import json
import math
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES'] = '5'
os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'

import torch
import ttnn
import ttml
from safetensors import safe_open
from transformers import Qwen2_5_VLConfig
from tenstorrent.ttml_qwen_language import TTMLQwenLanguage
from tenstorrent.verify_fusion_device import device_handles


def metrics(actual,reference):
    actual,reference = actual.double().flatten(),reference.double().flatten()
    error = ((actual-reference).norm()/reference.norm().clamp_min(1e-30)).item()
    cosine = torch.nn.functional.cosine_similarity(actual,reference,dim=0).item()
    return {'nrmse':error,'cosine':cosine,'passed':math.isfinite(error) and error <= 0.01 and cosine >= 0.9999}


def main():
    torch.set_num_threads(4)
    source = Path('/data/s2/minseok/rdt2-assets/rdt2_vq')
    root = Path('/data/s2/minseok/rdt2-assets/evidence')
    reference = torch.load(root/'qwen_language_block_reference/evidence.pt',weights_only=True,mmap=True)
    metadata = torch.load(root/'qwen_language_reference/evidence.pt',weights_only=True,mmap=True)
    index = json.loads((source/'model.safetensors.index.json').read_text())['weight_map']
    weights = {}
    for shard in sorted({v for k,v in index.items() if k.startswith('model.layers.0.')}):
        with safe_open(source/shard,framework='pt',device='cpu') as stream:
            for name in stream.keys():
                if name.startswith('model.layers.0.'):
                    weights[name] = stream.get_tensor(name)
    config = Qwen2_5_VLConfig.from_pretrained(source,local_files_only=True)
    output = root/'qwen_language_block_device'
    output.mkdir(exist_ok=True)
    report = {'passed':False,'pid':os.getpid(),'restricted_pci_device':5,'scope':__doc__,
              'source_sha256':{name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in
                               ['tenstorrent/ttml_qwen_language.py','tenstorrent/ttml_qwen_vision.py']},
              'thresholds':{'nrmse':0.01,'cosine':0.9999},'stage':'opening device'}
    (output/'result.json').write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context = ttml.autograd.AutoContext.get_instance()
    start = time.monotonic()
    context.open_device([1,1],[0])
    try:
        report['opened_device_files'] = device_handles()
        assert report['opened_device_files'] == [5]
        model = TTMLQwenLanguage(config,weights)
        _,rotations,mask,_,_ = model.prepare_inputs(metadata)
        x = ttml.autograd.Tensor.from_numpy(reference['input'].float().reshape(1,1,416,3584).numpy(),ttnn.TILE_LAYOUT,ttnn.bfloat16)
        x.set_requires_grad(True)
        report['stage'] = 'first native language layer forward'
        (output/'result.json').write_text(json.dumps(report,indent=2))
        y,cache = model.block(x,None,0,rotations,mask)
        actual = torch.from_numpy(y.to_numpy(ttnn.float32)).reshape_as(reference['expected'])
        report['forward'] = metrics(actual,reference['expected'])
        report['original_flash_forward'] = metrics(actual[:,:404],metadata['layers'][0])
        report['cache_errors'] = [metrics(torch.from_numpy(value.to_numpy(ttnn.float32)).reshape(1,4,416,128)[:,:,:404],expected)
                                  for value,expected in zip(cache,metadata['cache'][0])]
        torch.save({'actual':actual},output/'forward.pt')
        report['stage'] = 'first native language layer backward'
        (output/'result.json').write_text(json.dumps(report,indent=2))
        y.set_grad(ttnn.from_torch(reference['seed'].reshape(1,1,416,3584),dtype=ttnn.bfloat16,
                                 layout=ttnn.TILE_LAYOUT,device=context.get_device()))
        y.backward(False)
        report['input_gradient'] = metrics(ttnn.to_torch(x.get_grad()),reference['input_grad'])
        report['gradient_errors'],gradients = {},{}
        for name,expected in reference['gradients'].items():
            assert model.parameters[name].is_grad_initialized(),name
            value = ttnn.to_torch(model.parameters[name].get_grad()).reshape_as(expected)
            gradients[name] = value.bfloat16()
            report['gradient_errors'][name] = metrics(value,expected)
        torch.save({'actual':gradients,'input_grad':ttnn.to_torch(x.get_grad())},output/'gradients.pt')
        report['failures'] = [name for name,error in report['gradient_errors'].items() if not error['passed']]
        report['passed'] = report['forward']['passed'] and report['input_gradient']['passed'] and not report['failures']
        report['stage'] = 'complete' if report['passed'] else 'numerical gate remains open'
    finally:
        context.reset_graph()
        ttml.close_device_mesh()
        report['device_session_seconds'] = time.monotonic()-start
        (output/'result.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    assert report['passed']


if __name__ == '__main__':
    main()
