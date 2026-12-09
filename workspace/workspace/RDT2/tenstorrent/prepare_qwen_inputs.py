"""Run the original FM collate/processor on pinned real images, CPU only."""
import hashlib
import io
import json
from pathlib import Path

from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
from PIL import Image
from transformers import AutoProcessor
from rdt.dataset import collate_fn


def main():
    torch.set_num_threads(4)
    root = Path('outputs/tenstorrent/real_fixture')
    fixture = torch.load(root / 'evidence.pt', weights_only=True, map_location='cpu')
    assets = json.loads(Path('outputs/tenstorrent/vlm_assets.json').read_text())
    source = assets['sources'][0]
    assert source['repo_id'] == 'Qwen/Qwen2.5-VL-7B-Instruct'
    for item in source['files']:
        path = Path(item['path'])
        with path.open('rb') as stream:
            assert hashlib.file_digest(stream, 'sha256').hexdigest() == item['sha256']
    processor = AutoProcessor.from_pretrained('/data/s2/minseok/rdt2-assets/qwen_processor',
                    padding_side='left', use_fast=True, local_files_only=True)
    records = []
    report = {'preprocessing_passed': False, 'native_qualified': False, 'npu_executions': 0,
              'scope': 'Original rdt.dataset.collate_fn and pinned base Qwen processor, real images/instructions',
              'processor_revision': source['revision'], 'samples': []}
    for sample in fixture['samples']:
        example = {'image': Image.open(io.BytesIO(sample['image_jpeg'])).convert('RGB'),
                   'action': sample['actions_raw'].squeeze(0).numpy(), 'meta': sample['meta']}
        instructions = {sample['meta']['sub_task_instruction_key']: sample['instruction']}
        batch = collate_fn([example], processor, instructions, image_corruption=False, state_dim=20)
        assert torch.equal(batch['states'], sample['state']) and torch.equal(batch['actions'], sample['actions_raw'])
        inputs = dict(batch['vision_language_model_inputs'])
        assert torch.isfinite(inputs['pixel_values']).all() and inputs['attention_mask'].all()
        assert (inputs['input_ids'] == processor.image_token_id).sum() == inputs['image_grid_thw'].prod(-1).sum() // 4
        records.append({'key': sample['key'], 'inputs': inputs})
        report['samples'].append({'key': sample['key'], 'input_shapes': {k: list(v.shape) for k, v in inputs.items()},
                                  'image_grid_thw': inputs['image_grid_thw'].tolist()})
    torch.save({'samples': records, 'processor_revision': source['revision']}, root / 'qwen_inputs.pt')
    report['evidence_sha256'] = hashlib.sha256((root / 'qwen_inputs.pt').read_bytes()).hexdigest()
    report['preprocessing_passed'] = True
    (root / 'qwen_inputs.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
