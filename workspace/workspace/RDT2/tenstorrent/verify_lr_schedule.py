"""CPU-only all-10001-step parity with the pinned original HF scheduler."""
import json
import sys
from pathlib import Path

from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()
sys.path.insert(0,'/workspace/state/rdt2/peft-python')

import torch
from transformers import get_scheduler
from tenstorrent.lr_schedule import CosineWarmup


class MetadataOptimizer:
    def get_initial_lr(self):
        return 1e-4

    def set_lr(self,value):
        self.lr = value


def main():
    p = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([p],lr=1e-4)
    original = get_scheduler('cosine',optimizer,num_warmup_steps=500,num_training_steps=10000)
    metadata = MetadataOptimizer()
    native = CosineWarmup(metadata)
    errors = []
    milestones = {}
    for step in range(10001):
        expected = original.get_last_lr()[0]
        errors.append(abs(metadata.lr-expected))
        assert metadata.lr == expected,(step,metadata.lr,expected)
        if step in [0,1,499,500,501,5000,9999,10000]:
            milestones[step] = metadata.lr
            restored_optimizer = MetadataOptimizer()
            restored = CosineWarmup(restored_optimizer)
            restored.load_state_dict(native.state_dict())
            assert restored_optimizer.lr == expected
            restored.step()
            native.step()
            assert restored_optimizer.lr == metadata.lr
        else:
            native.step()
        optimizer.step()
        original.step()
    root = Path('outputs/tenstorrent/lr_schedule')
    root.mkdir(exist_ok=True)
    report = {'passed':True,'npu_executions':0,'reference':'Pinned transformers 4.51.3 get_scheduler(cosine), warmup=500, total=10000',
              'compared_steps':10001,'max_absolute_error':max(errors),'milestones':milestones,'milestone_state_restore_passed':True}
    (root/'result.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
