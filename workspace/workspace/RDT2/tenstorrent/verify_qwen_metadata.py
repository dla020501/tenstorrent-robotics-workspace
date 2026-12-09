"""Check raw-input metadata against original FP32-buffer model oracles."""
import hashlib
import json
from pathlib import Path

from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
from transformers import Qwen2_5_VLConfig
from tenstorrent.qwen_metadata import prepare_metadata


def main():
    root = Path('/data/s2/minseok/rdt2-assets')
    text = torch.load(root/'evidence/qwen_language_reference/evidence.pt',weights_only=True,mmap=True)
    vision = torch.load(root/'evidence/qwen_vision_reference_original/evidence.pt',weights_only=True,mmap=True)
    config = Qwen2_5_VLConfig.from_pretrained(root/'rdt2_vq',local_files_only=True)
    a,b = prepare_metadata(config,text['raw_inputs'])
    checks = {'text.'+name:torch.equal(a[name],text[name]) for name in ['position_ids','cos','sin']}
    checks.update({'vision.'+name:torch.equal(value,vision[name]) for name,value in b.items()})
    report = {'passed':all(checks.values()),'npu_executions':0,'learned_host_operations':0,'checks':checks,
              'source_sha256':hashlib.sha256(Path('tenstorrent/qwen_metadata.py').read_bytes()).hexdigest()}
    (root/'evidence/qwen_language_reference/metadata_result.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    assert report['passed']


if __name__ == '__main__':
    main()
