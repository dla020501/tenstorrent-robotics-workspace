"""Actual frozen RDT2-VQ CPU KV reference for one real robot sample.

Never runs in the native expert's forward/backward. This supplies a recorded
conditioning fixture; native vision/language qualification remains required.
"""
import hashlib
import json
from pathlib import Path

from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
import transformers
from transformers import Qwen2_5_VLForConditionalGeneration


def main():
    torch.set_num_threads(4)
    root = Path('outputs/tenstorrent/real_fixture')
    assets = json.loads(Path('outputs/tenstorrent/vlm_assets.json').read_text())
    assert assets['complete']
    source = assets['sources'][1]
    assert source['repo_id'] == 'robotics-diffusion-transformer/RDT2-VQ'
    for item in source['files']:
        with Path(item['path']).open('rb') as stream:
            assert hashlib.file_digest(stream, 'sha256').hexdigest() == item['sha256']
    fixture = torch.load(root / 'evidence.pt', weights_only=True, map_location='cpu')['samples'][0]
    inputs = torch.load(root / 'qwen_inputs.pt', weights_only=True, map_location='cpu')['samples'][0]
    assert fixture['key'] == inputs['key']
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained('/data/s2/minseok/rdt2-assets/rdt2_vq',
                local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa').eval().requires_grad_(False)
    with torch.inference_mode():
        output = model(**inputs['inputs'], use_cache=True, logits_to_keep=1)
    config = json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    selected = config['selected_layers']
    cache = [(output.past_key_values.layers[i].keys.clone(), output.past_key_values.layers[i].values.clone()) for i in selected]
    length = inputs['inputs']['input_ids'].shape[-1]
    assert len(cache) == 14 and all(tuple(k.shape) == tuple(v.shape) == (1, 4, length, 128) for k, v in cache)
    assert all(k.dtype == v.dtype == torch.bfloat16 and torch.isfinite(k).all() and torch.isfinite(v).all() for k, v in cache)
    actions = fixture['actions'].to(torch.bfloat16)
    evidence = {'state': fixture['state'].to(torch.bfloat16), 'actions': actions,
                'noise': torch.randn(actions.shape, generator=torch.Generator().manual_seed(20261104), dtype=torch.bfloat16),
                'timestep': torch.tensor([0.375], dtype=torch.float32), 'cache': cache,
                'mask': inputs['inputs']['attention_mask'].bool(), 'sample_key': fixture['key'],
                'conditioning_revision': source['revision']}
    torch.save(evidence, root / 'fm_inputs.pt')
    report = {'cpu_reference_computed': True, 'native_conditioning_qualified': False, 'npu_executions': 0,
              'torch_version': torch.__version__, 'transformers_version': transformers.__version__,
              'checkpoint_revision': source['revision'], 'sample_key': fixture['key'],
              'model_parameters': sum(p.numel() for p in model.parameters()), 'selected_layers': selected,
              'cache_shapes': [list(k.shape) for k, _ in cache],
              'evidence_sha256': hashlib.sha256((root / 'fm_inputs.pt').read_bytes()).hexdigest()}
    (root / 'qwen_reference.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
