"""Run the original nested VQ collator on pinned real robot samples, CPU only."""
import ast
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
from PIL import Image
from transformers import AutoProcessor


def main():
    torch.set_num_threads(4)
    fixture = torch.load('outputs/tenstorrent/real_fixture/evidence.pt',weights_only=True,map_location='cpu')
    processor = AutoProcessor.from_pretrained('/data/s2/minseok/rdt2-assets/qwen_processor',
                    use_fast=True,local_files_only=True)
    processor.tokenizer.add_tokens(['<action>'],special_tokens=True)
    source = Path('train.py').read_text()
    tree = ast.parse(source)
    train = next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name == 'train')
    collate = next(node for node in train.body if isinstance(node,ast.FunctionDef) and node.name == 'collate_fn')
    # Compile the unchanged original collator body without importing the CUDA,
    # distributed trainer or optional augmentation dependencies around it.
    namespace = {'torch':torch,'processor':processor,'args':SimpleNamespace(image_corruption=False),
                 'instructions':{s['meta']['sub_task_instruction_key']:s['instruction'] for s in fixture['samples']}}
    exec(compile(ast.Module(body=[collate],type_ignores=[]),'train.py','exec'),namespace)
    records = []
    for sample in fixture['samples']:
        example = {'image':Image.open(io.BytesIO(sample['image_jpeg'])).convert('RGB'),
                   'action_token':sample['dataset_tokens'][0].numpy(),'meta':sample['meta']}
        batch = namespace['collate_fn']([example])
        assert batch['labels'].shape == batch['input_ids'].shape and batch['attention_mask'].all()
        records.append({'key':sample['key'],'inputs':dict(batch),'dataset_tokens':sample['dataset_tokens']})
    output = Path('/data/s2/minseok/rdt2-assets/evidence/vq_training_inputs')
    output.mkdir(exist_ok=True)
    torch.save({'samples':records},output/'evidence.pt')
    report = {'passed':True,'npu_executions':0,'scope':'Original train.py VQ collator, pinned dataset action tokens and processor',
              'train_source_sha256':hashlib.sha256(source.encode()).hexdigest(),
              'collator_ast_sha256':hashlib.sha256(ast.dump(collate).encode()).hexdigest(),
              'evidence_sha256':hashlib.file_digest((output/'evidence.pt').open('rb'),'sha256').hexdigest(),
              'samples':[{'key':s['key'],'length':s['inputs']['input_ids'].shape[-1],
                          'supervised_tokens':int((s['inputs']['labels'][:,1:] != -100).sum())} for s in records]}
    (output/'result.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
