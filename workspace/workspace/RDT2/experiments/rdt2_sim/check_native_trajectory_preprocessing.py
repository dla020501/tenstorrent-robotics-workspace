"""Check both Transformers versions prepare identical recorded trajectory inputs."""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
from pathlib import Path

import torch
import transformers
from PIL import Image
from transformers import AutoProcessor


def main():
    torch.set_num_threads(4)
    assets = Path('/data/s2/minseok/rdt2-assets'); root = assets / 'evidence/native_cpu_initialized_20261108'
    path = root / 'trajectory_preprocessing_comparison.json'; assert not path.exists()
    report = json.loads((root / 'cpu_numeric_on_native_trajectories.json').read_text()); assert report['completed']
    artifact = root / 'cpu_numeric_on_native_trajectories.pt'
    assert hashlib.file_digest(artifact.open('rb'), 'sha256').hexdigest() == report['artifact_sha256']
    records = torch.load(artifact, weights_only=True, map_location='cpu')
    processor = AutoProcessor.from_pretrained(assets / 'qwen_processor', padding_side='left', use_fast=True, local_files_only=True)
    result = {'scope': __doc__, 'completed': True, 'torch_version': torch.__version__,
        'transformers_version': transformers.__version__, 'model_executions': 0, 'npu_executions': 0,
        'cpu_process_npu_access_denied': True, 'records': []}
    for record in records:
        case = record['case']; image = Image.open(case['image']).convert('RGB')
        messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': record['instruction']}]}]
        text = processor.apply_chat_template(messages, add_generation_prompt=False) + '<|im_start|>assistant\n<|quad_start|>'
        raw = dict(processor(text=[text], images=[[image]], return_tensors='pt', padding=True))
        equal = {key: torch.equal(raw[key], record['raw_inputs'][key]) for key in ['input_ids', 'attention_mask', 'pixel_values', 'image_grid_thw']}
        result['records'].append({'phase': case['phase'], 'seed': case['seed'], 'query': case['query'], 'inputs_bitwise_equal': equal})
    result['all_inputs_bitwise_equal'] = all(all(row['inputs_bitwise_equal'].values()) for row in result['records'])
    result['source_sha256'] = {str(source): hashlib.file_digest(source.open('rb'), 'sha256').hexdigest()
        for source in [Path(__file__), Path('tenstorrent/fm_policy.py')]}
    path.write_text(json.dumps(result, indent=2) + '\n'); print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
