"""Check exact CPU KV equality when omitting unused decoder layers/text logits."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
import time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from rdt.dataset import collate_fn


def main():
    torch.set_num_threads(16)
    assert torch.__version__ == '2.7.1+cpu' and not torch.cuda.is_available()
    assets = Path('/data/s2/minseok/rdt2-assets')
    root = assets / 'evidence/cpu_training_20261108'
    data_root = assets / 'evidence/three_hour_20261108/short_yaw_run/sim_dataset'
    records = torch.load(root / 'corrected_cpu_features.pt', weights_only=True, map_location='cpu', mmap=True)
    cases = [records['train'][0], records['heldout'][5]]
    config = json.loads(Path('outputs/tenstorrent/checkpoint/source.json').read_text())['config']
    selected = config['selected_layers']; assert selected == list(range(14))
    processor = AutoProcessor.from_pretrained(assets / 'qwen_processor', padding_side='left', use_fast=True, local_files_only=True)
    qwen = Qwen2_5_VLForConditionalGeneration.from_pretrained(assets / 'rdt2_vq', local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa').eval().requires_grad_(False)
    original_layers = len(qwen.model.layers)
    assert original_layers > max(selected) + 1
    qwen.model.layers = torch.nn.ModuleList(qwen.model.layers[:max(selected) + 1])
    qwen.lm_head = torch.nn.Identity()
    instructions = json.loads((data_root / 'instructions.json').read_text()); rows = []
    for record in cases:
        image = np.asarray(Image.open(data_root / record['key'] / 'image.jpg').convert('RGB'))
        image = Image.fromarray(np.concatenate([image[:, 384:], image[:, :384]], axis=1))
        sample = {'image': image, 'action': record['actions'][0].numpy(), 'meta': record['meta']}
        batch = collate_fn([sample], processor, instructions, image_corruption=False, state_dim=20)
        raw = dict(batch['vision_language_model_inputs']); begin = time.monotonic()
        with torch.inference_mode(): output = qwen(**raw, use_cache=True)
        elapsed = time.monotonic() - begin
        assert torch.equal(raw['attention_mask'].bool(), record['mask'])
        comparisons = [torch.equal(value, record['cache'][index][part]) for index in selected
                       for part, value in enumerate(output.past_key_values[index])]
        assert len(comparisons) == 28 and all(comparisons)
        rows.append({'key': record['key'], 'all28_consumed_kv_tensors_bitwise_equal_to_full_forward': True,
                     'prefix_forward_seconds': elapsed, 'cache_shape': list(record['cache'][0][0].shape)})
    report = {'passed': True, 'scope': __doc__, 'npu_executions': 0, 'cuda_executions': 0,
              'original_decoder_layers': original_layers, 'executed_decoder_layers': 14,
              'text_logits_computed': False, 'model_weights_changed': False,
              'comparisons': rows, 'limit': 'Two registered recorded frames; conditioning uses only layers0..13; no text-generation equivalence claim',
              'source_sha256': hashlib.file_digest(Path(__file__).open('rb'), 'sha256').hexdigest()}
    (root / 'cpu_conditioner_prefix_qualification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
