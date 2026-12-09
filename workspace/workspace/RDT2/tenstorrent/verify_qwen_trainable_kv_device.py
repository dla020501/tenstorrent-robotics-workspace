"""Checkpointed language KV adjoints against a direct native decoder.

One actual pretrained decoder and final norm, with nonzero LoRA B fixtures.
Tests hidden+KV, KV-only and legacy hidden-only seeds at both padded lengths.
This isolates graph correctness; it is not full-model CPU qualification.
"""
import hashlib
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
from tenstorrent.qwen_metadata import prepare_metadata
from tenstorrent.ttml_qwen_language import TTMLQwenLanguage
from tenstorrent.ttml_qwen_vision import VisionHeads
from tenstorrent.ttml_lora import LoraAdapters
from tenstorrent.ttml_ops import Concat
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261105)
    root=Path('/data/s2/minseok/rdt2-assets/evidence')
    source=Path('/data/s2/minseok/rdt2-assets/rdt2_vq')
    output=root/'qwen_trainable_kv_device'
    output.mkdir(exist_ok=True)
    e=torch.load(root/'qwen_language_block_reference/evidence.pt',weights_only=True)
    metadata=torch.load(root/'qwen_language_reference/evidence.pt',weights_only=True)
    training=torch.load(root/'vq_training_inputs/evidence.pt',weights_only=True)['samples'][0]
    cfg=Qwen2_5_VLConfig.from_pretrained(source,local_files_only=True)
    training_metadata,_=prepare_metadata(cfg,training['inputs'])
    index=json.loads((source/'model.safetensors.index.json').read_text())['weight_map']
    names=[name for name in index if name.startswith('model.layers.0.') or name=='model.norm.weight']
    weights={}
    for shard in sorted({index[name] for name in names}):
        with safe_open(source/shard,framework='pt',device='cpu') as stream:
            for name in names:
                if index[name]==shard:weights[name]=stream.get_tensor(name)
    adapters={name:value.clone() for name,value in torch.load(root/'lora_reference/initial_adapters.pt',weights_only=True).items()
              if name.startswith('model.layers.0.')}
    for name,value in adapters.items():
        if '.lora_B.' in name:value.add_(torch.randn_like(value)*0.001)
    report={'passed':False,'pid':os.getpid(),'restricted_pci_device':5,'scope':__doc__,'cases':[],
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path('tenstorrent')/name for name in ['ttml_qwen_language.py','ttml_qwen_conditioner.py','ttml_lora.py','ttml_ops.py']]}}
    (output/'result.json').write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance()
    start=time.monotonic()
    context.open_device([1,1],[0])
    try:
        report['opened_device_files']=device_handles()
        assert report['opened_device_files']==[5]
        model=TTMLQwenLanguage(cfg,weights)
        model.adapters=LoraAdapters(model,adapters)
        model.adapters.training=True
        cfg.text_config.num_hidden_layers=1
        optimizer=ttml.optimizers.AdamWFullPrecision(model.adapters.parameters,
            ttml.optimizers.AdamWFullPrecisionConfig.make(lr=1e-4,beta1=0.9,beta2=0.999,epsilon=1e-8,weight_decay=0.01))
        for rows,meta in [(416,metadata),(448,training_metadata)]:
            _,rotations,mask,_,length=model.prepare_inputs(meta)
            values=torch.nn.functional.pad(e['input'].reshape(1,1,416,3584),(0,0,0,rows-416))
            for mode in ['hidden_kv','kv_only','hidden_only_no_cache']:
                no_cache=mode=='hidden_only_no_cache'
                record={'rows':rows,'valid_tokens':length,'seed_mode':mode}
                seed=torch.randn(1,1,rows,3584 if no_cache else 4608).bfloat16()/64
                seed[:,:,length:]=0
                if mode=='kv_only':seed[...,:3584]=0
                results=[]
                for checkpoint in [False,True]:
                    optimizer.zero_grad();context.reset_graph()
                    x=ttml.autograd.Tensor.from_numpy(values.float().numpy(),ttnn.TILE_LAYOUT,ttnn.bfloat16)
                    x.set_requires_grad(True)
                    if checkpoint:
                        hidden,cache=model.forward(x,rotations,mask,return_cache=not no_cache)
                        if no_cache:assert not cache
                        else:
                            assert len(cache)==1 and all(value.get_requires_grad() for value in cache[0])
                            key,value=cache[0]
                    else:
                        hidden,(key,value)=model.block(x,None,0,rotations,mask)
                        hidden=model.norm(hidden,'model.norm')
                    packed=hidden if no_cache else Concat.apply(3,hidden,VisionHeads.apply(key,4,True),VisionHeads.apply(value,4,True))
                    actual=torch.from_numpy(packed.to_numpy(ttnn.float32))
                    packed.set_grad(ttnn.from_torch(seed,dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=context.get_device()))
                    packed.backward(False)
                    gradients={name:ttnn.to_torch(p.get_grad()).float() for name,p in model.adapters.parameters.items()}
                    assert len(gradients)==14
                    assert all(not p.is_grad_initialized() for p in model.parameters.values())
                    results.append((actual,ttnn.to_torch(x.get_grad()).float(),gradients))
                a,b=results
                record['outputs_bitwise_exact']=torch.equal(a[0].view(torch.int32),b[0].view(torch.int32))
                record['input_gradient_bitwise_exact']=torch.equal(a[1].view(torch.int32),b[1].view(torch.int32))
                record['different_adapter_gradients']=[name for name in a[2] if not torch.equal(a[2][name].view(torch.int32),b[2][name].view(torch.int32))]
                record['nonzero_adapters']=sum(bool(value.any()) for value in b[2].values())
                record['passed']=record['outputs_bitwise_exact'] and record['input_gradient_bitwise_exact'] and not record['different_adapter_gradients']
                report['cases'].append(record)
                (output/'result.json').write_text(json.dumps(report,indent=2))
                assert record['passed'],record
        report['passed']=True
    finally:
        context.reset_graph();ttml.close_device_mesh()
        report['device_session_seconds']=time.monotonic()-start
        (output/'result.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
