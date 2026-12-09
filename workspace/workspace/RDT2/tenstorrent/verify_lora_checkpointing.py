"""Reproduce frozen-vision-input LoRA loss of grads with reentrant checkpoint."""
import json
import sys
import warnings
from pathlib import Path

from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()
sys.path.insert(0,'/workspace/state/rdt2/peft-python')

import torch
from peft.tuners.lora.layer import Linear
from torch.utils.checkpoint import checkpoint
from transformers import Qwen2_5_VLConfig
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLVisionBlock


def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261104)
    cfg = Qwen2_5_VLConfig.from_pretrained('/data/s2/minseok/rdt2-assets/rdt2_vq',local_files_only=True).vision_config
    block = Qwen2_5_VLVisionBlock(cfg,attn_implementation='sdpa').bfloat16().requires_grad_(False)
    for name in ['gate_proj','up_proj','down_proj']:
        layer = Linear(getattr(block.mlp,name),'default',r=8,lora_alpha=8,lora_dropout=0.1,init_lora_weights='gaussian')
        layer.lora_A['default'].float()
        layer.lora_B['default'].float()
        setattr(block.mlp,name,layer)
    x = torch.randn(32,1280).bfloat16()
    cu = torch.tensor([0,32],dtype=torch.int32)
    rotations = (torch.ones(32,80),torch.zeros(32,80))
    with warnings.catch_warnings(record=True) as messages,torch.autocast('cpu',dtype=torch.bfloat16):
        old = checkpoint(block,x,cu,None,rotations,use_reentrant=True)
    assert not old.requires_grad
    with torch.autocast('cpu',dtype=torch.bfloat16):
        fixed = checkpoint(block,x,cu,None,rotations,use_reentrant=False)
        fixed.float().square().mean().backward()
    trainable = {name:p for name,p in block.named_parameters() if p.requires_grad}
    assert len(trainable) == 6 and all(p.grad is not None for p in trainable.values())
    report = {'passed':True,'npu_executions':0,'scope':'Actual Qwen2.5-VL vision block architecture with frozen raw input and LoRA; synthetic 32-token input',
              'reentrant_output_requires_grad':old.requires_grad,'nonreentrant_output_requires_grad':fixed.requires_grad,
              'nonreentrant_all_six_adapter_gradients_present':True,'reentrant_warnings':[str(w.message) for w in messages]}
    root = Path('/data/s2/minseok/rdt2-assets/evidence/lora_reference')
    (root/'checkpointing_result.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
