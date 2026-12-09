"""Isolate CPU padding/attention effects on the retained official training input."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import transformers
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import Qwen2_5_VLForConditionalGeneration


def error(actual, expected):
    a, b = actual.double(), expected.double()
    assert a.shape == b.shape and torch.isfinite(a).all() and torch.isfinite(b).all()
    return {'NRMSE': float((a-b).norm()/b.norm()), 'max_abs': float((a-b).abs().max()),
            'exact_fraction': float((a == b).float().mean())}


class Capture:
    def __init__(self, name, outputs):
        self.name, self.outputs = name, outputs

    def __call__(self, module, inputs, output):
        value = output[0] if isinstance(output, tuple) else output
        self.outputs[self.name] = value.detach().clone()


def main():
    torch.set_num_threads(16)
    source = Path('/data/s2/minseok/rdt2-assets/evidence/official_recipe_20261116')
    out = Path('/data/s2/minseok/rdt2-assets/evidence/qwen_groot_repair_20261117')
    out.mkdir(exist_ok=True)
    assert not (out/'CPU_trace_summary.json').exists()
    batch = torch.load(source/'inputs/batch_000000001.pt', weights_only=True, mmap=True)
    raw = batch['raw']
    valid = raw['attention_mask'][0].bool()
    length = int(valid.sum())
    grid = raw['image_grid_thw'][:1]
    padded = {k: raw[k][:1].clone() for k in ['input_ids', 'attention_mask']}
    padded.update(image_grid_thw=grid, pixel_values=raw['pixel_values'][:int(grid.prod())])
    trimmed = dict(padded, input_ids=padded['input_ids'][:,valid], attention_mask=torch.ones(1,length,dtype=padded['attention_mask'].dtype))
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        '/data/s2/minseok/rdt2-assets/rdt2_vq', local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa').to(dtype=torch.bfloat16).eval().requires_grad_(False)
    model.model.layers = torch.nn.ModuleList(model.model.layers[:14])
    model.lm_head = torch.nn.Identity()
    taps, handles = {}, []
    names = {'visual.patch_embed', 'visual.merger', 'model.embed_tokens'}
    names.update('visual.blocks.0.' + part for part in ['norm1','norm2','attn.qkv','attn.proj','mlp.gate_proj','mlp.up_proj','mlp.down_proj'])
    names.update('model.layers.0.' + part for part in ['input_layernorm','post_attention_layernorm','self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj','mlp.gate_proj','mlp.up_proj','mlp.down_proj'])
    for name, module in model.named_modules():
        if name in names:
            handles.append(module.register_forward_hook(Capture(name,taps)))
    summaries, caches = {}, {}
    cases = [('padded_default',padded,None),
             ('trimmed_default',trimmed,None),
             ('padded_math',padded,SDPBackend.MATH),('trimmed_math',trimmed,SDPBackend.MATH)]
    for label, inputs, backend in cases:
        taps.clear()
        start = time.monotonic()
        with torch.inference_mode(), sdpa_kernel(backend) if backend is not None else nullcontext():
            result = model(**inputs,use_cache=True)
        cache = [tuple(value[:,:,-length:].detach().clone() for value in result.past_key_values[i]) for i in range(14)]
        caches[label] = cache
        reference = batch['cpu_diagnostic_first_sample_cache']
        rows = [dict(layer=i,kind=kind,**error(value,reference[i][j][:,:,-length:]))
                for i,pair in enumerate(cache) for j,(kind,value) in enumerate(zip(['K','V'],pair))]
        summaries[label] = {'seconds':time.monotonic()-start,'vs_official_CPU':rows,
                            'max_KV_NRMSE':max(row['NRMSE'] for row in rows)}
        torch.save({'raw':inputs,'taps':dict(taps),'cache':cache}, out/(label+'.pt'))
        print(json.dumps({'case':label,'max_KV_NRMSE':summaries[label]['max_KV_NRMSE'],'seconds':summaries[label]['seconds']}),flush=True)
        del result
    for handle in handles:
        handle.remove()
    report = {'scope':'fresh CPU execution on first retained official augmented training input; no NPU execution',
        'torch':torch.__version__,'transformers':transformers.__version__,'valid_length':length,
        'rotary_buffers':{name:str(value.dtype) for name,value in model.named_buffers() if 'inv_freq' in name},
        'padded_length':int(padded['input_ids'].shape[1]),'cases':summaries,
        'source_input_sha256':hashlib.file_digest((source/'inputs/batch_000000001.pt').open('rb'),'sha256').hexdigest()}
    (out/'CPU_trace_summary.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
