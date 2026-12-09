"""Record the actual RDT2-VQ language inputs, all 28 layers and KV caches.

CPU oracle only. Native integration must generate image features/embeddings
on device; recorded learned inputs are used only for isolated diagnostics.
"""
import hashlib
import json
from pathlib import Path

from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
from transformers import Qwen2_5_VLForConditionalGeneration


def capture_inputs(module,args,kwargs):
    module.observed_inputs = {name:kwargs[name].detach().clone() for name in ['inputs_embeds','position_ids']}


def capture_layer(module,args,output):
    module.observed_output = output.detach().clone()


def capture_vision(module,args,output):
    module.observed_output = output.pooler_output.detach().clone()


def main():
    torch.set_num_threads(4)
    root = Path('/data/s2/minseok/rdt2-assets/evidence/qwen_language_reference')
    root.mkdir(exist_ok=True)
    sample = torch.load('outputs/tenstorrent/real_fixture/qwen_inputs.pt',weights_only=True,map_location='cpu')['samples'][0]
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained('/data/s2/minseok/rdt2-assets/rdt2_vq',
        local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').eval().requires_grad_(False)
    language = model.model.language_model
    language.register_forward_pre_hook(capture_inputs,with_kwargs=True)
    model.model.visual.register_forward_hook(capture_vision)
    for layer in language.layers:
        layer.register_forward_hook(capture_layer)
    with torch.inference_mode():
        result = model(**sample['inputs'],use_cache=True,logits_to_keep=1)
        captured = language.observed_inputs
        positions = captured['position_ids'][-3:]
        cos,sin = language.rotary_emb(captured['inputs_embeds'],positions)
    cache = [(layer.keys.clone(),layer.values.clone()) for layer in result.past_key_values.layers]
    old = torch.load('outputs/tenstorrent/real_fixture/fm_inputs.pt',weights_only=True,map_location='cpu')
    assert len(cache) == len(language.layers) == 28
    assert all(torch.equal(a,b) for actual,expected in zip(cache,old['cache']) for a,b in zip(actual,expected))
    evidence = {'sample_key':sample['key'],'raw_inputs':sample['inputs'],**captured,
                'cos':cos.clone(),'sin':sin.clone(),'vision_features':model.model.visual.observed_output,
                'layers':[layer.observed_output for layer in language.layers], 'cache':cache,
                'expected_logits':result.logits.detach().clone()}
    torch.save(evidence,root/'evidence.pt')
    report = {'passed':True,'npu_executions':0,'scope':'Original full RDT2-VQ CPU reference, not a native fallback',
              'sample_key':sample['key'],'checkpoint_revision':'ec7e7f3aa4259224481c3cbd5816cc3f35354bec',
              'layers':28,'selected_fm_cache_exact':True,'input_shape':list(captured['inputs_embeds'].shape),
              'positions_shape':list(captured['position_ids'].shape),'evidence_path':str(root/'evidence.pt'),
              'evidence_sha256':hashlib.file_digest((root/'evidence.pt').open('rb'),'sha256').hexdigest()}
    (root/'result.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
