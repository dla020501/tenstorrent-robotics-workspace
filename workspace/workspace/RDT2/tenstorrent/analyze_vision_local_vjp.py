"""CPU-only derivative replay at native vision inputs and upstream seeds.

This isolates local backward correctness from accumulation of BF16 forward
perturbations. It cannot turn a failed full-model gradient gate into a pass.
"""
import hashlib
import json
import math
from pathlib import Path

from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
from safetensors import safe_open
from torch.nn.attention import SDPBackend,sdpa_kernel
from transformers import Qwen2_5_VLConfig
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLVisionBlock,Qwen2_5_VLPatchMerger


def metrics(actual,reference):
    a,b = actual.double().flatten(),reference.double().flatten()
    error = ((a-b).norm()/b.norm().clamp_min(1e-30)).item()
    cosine = torch.nn.functional.cosine_similarity(a,b,dim=0).item()
    return {'nrmse':error,'cosine':cosine,'passed':math.isfinite(error) and error <= 0.01 and cosine >= 0.9999}


def main():
    torch.set_num_threads(4)
    root = Path('/data/s2/minseok/rdt2-assets/evidence')
    e = torch.load(root/'qwen_vision_reference/evidence.pt',weights_only=True,mmap=True,map_location='cpu')
    native = torch.load(root/'qwen_vision_device/gradients.pt',weights_only=True,mmap=True,map_location='cpu')
    states = torch.load(root/'qwen_vision_device/states.pt',weights_only=True,mmap=True,map_location='cpu')
    source = Path('/data/s2/minseok/rdt2-assets/rdt2_vq')
    config = Qwen2_5_VLConfig.from_pretrained(source,local_files_only=True).vision_config
    config._attn_implementation = 'sdpa'
    index = json.loads((source/'model.safetensors.index.json').read_text())['weight_map']
    weights = {}
    for shard in sorted({v for k,v in index.items() if k.startswith('visual.')}):
        with safe_open(source/shard,framework='pt',device='cpu') as stream:
            for key in stream.keys():
                if key.startswith('visual.'):
                    weights[key.removeprefix('visual.')] = stream.get_tensor(key)
    report = {'npu_executions':0,'passed':False,'scope':'Local VJPs at actual native BF16 inputs and identical native upstream seeds; full-model qualification separate',
              'thresholds':{'nrmse':0.01,'cosine':0.9999},'metric_accumulation_dtype':'float64',
              'states_sha256':hashlib.file_digest((root/'qwen_vision_device/states.pt').open('rb'),'sha256').hexdigest(),
              'parameter_errors':{},'input_errors':{},'forward_errors':{}}
    for layer in range(config.depth):
        prefix = f'blocks.{layer}.'
        block = Qwen2_5_VLVisionBlock(config).bfloat16()
        block.load_state_dict({name.removeprefix(prefix):value for name,value in weights.items() if name.startswith(prefix)},strict=True,assign=True)
        input_name = f'block_{layer-1}' if layer else 'patch'
        x = states['values'][input_name].detach().requires_grad_()
        with sdpa_kernel(SDPBackend.MATH):
            y = block(x,cu_seqlens=e['cu_seqlens'] if layer in config.fullatt_block_indexes else e['cu_window_seqlens'],
                      position_embeddings=(e['cos'],e['sin']))
            y.backward(states['seeds'][f'block_{layer}'])
        report['forward_errors'][f'block_{layer}'] = metrics(states['values'][f'block_{layer}'],y.detach())
        report['input_errors'][f'block_{layer}'] = metrics(states['seeds'][input_name],x.grad)
        for name,p in block.named_parameters():
            report['parameter_errors'][prefix+name] = metrics(native['actual'][prefix+name],p.grad)
        print('replayed',layer,flush=True)
    merger = Qwen2_5_VLPatchMerger(dim=config.out_hidden_size,context_dim=config.hidden_size,
                                  spatial_merge_size=config.spatial_merge_size).bfloat16()
    merger.load_state_dict({name.removeprefix('merger.'):value for name,value in weights.items() if name.startswith('merger.')},strict=True,assign=True)
    x = states['values']['block_31'].detach().requires_grad_()
    merger(x).backward(e['seed'][e['window_index']])
    for name,p in merger.named_parameters():
        report['parameter_errors']['merger.'+name] = metrics(native['actual']['merger.'+name],p.grad)
    report['input_errors']['merger'] = metrics(states['seeds']['block_31'],x.grad)
    pixels = e['pixel_values'].reshape(-1,4,e['pixel_values'].shape[-1])[e['window_index']].reshape_as(e['pixel_values'])
    pixels = pixels.detach().requires_grad_()
    weight = weights['patch_embed.proj.weight'].reshape(config.hidden_size,-1).detach().requires_grad_()
    torch.nn.functional.linear(pixels,weight).backward(states['seeds']['patch'])
    report['parameter_errors']['patch_embed.proj.weight'] = metrics(native['actual']['patch_embed.proj.weight'].reshape_as(weight),weight.grad)
    dx = pixels.grad.reshape(-1,4,pixels.shape[-1])[torch.argsort(e['window_index'])].reshape_as(pixels)
    report['input_errors']['patch_embed'] = metrics(native['pixel_grad'],dx)
    report['parameter_failures'] = [name for name,err in report['parameter_errors'].items() if not err['passed']]
    report['input_failures'] = [name for name,err in report['input_errors'].items() if not err['passed']]
    report['passed'] = not report['parameter_failures'] and not report['input_failures']
    Path('outputs/tenstorrent/qwen_vision_device/local_vjp_audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ['parameter_errors','input_errors','forward_errors']},indent=2))
    assert report['passed']


if __name__ == '__main__':
    main()
