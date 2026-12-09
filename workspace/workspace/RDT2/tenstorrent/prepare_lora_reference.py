"""Pinned actual PEFT setup, all-target VQ training step, no NPU access."""
import hashlib
import json
import sys
from pathlib import Path

from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()
sys.path.insert(0,'/workspace/state/rdt2/peft-python')

import torch
import peft
import transformers
from peft import LoraConfig,get_peft_model
from transformers import Qwen2_5_VLForConditionalGeneration


def canonical_name(name):
    return name.removeprefix('base_model.model.').replace('.lora_A.default.','.lora_A.').replace('.lora_B.default.','.lora_B.')


def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261104)
    root = Path('/data/s2/minseok/rdt2-assets/evidence/lora_reference')
    root.mkdir(exist_ok=True)
    sample = torch.load(root.parent/'vq_training_inputs/evidence.pt',weights_only=True)['samples'][0]
    inputs = {k:v for k,v in sample['inputs'].items() if k != 'mm_token_type_ids'}
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained('/data/s2/minseok/rdt2-assets/rdt2_vq',
        local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa')
    config = LoraConfig(r=8,lora_alpha=8,lora_dropout=0.1,init_lora_weights='gaussian',
        target_modules=['down_proj','o_proj','k_proj','q_proj','gate_proj','up_proj','v_proj'],use_dora=False)
    model = get_peft_model(base,config)
    model.enable_input_require_grads()
    parameters = {canonical_name(name):p for name,p in model.named_parameters() if p.requires_grad}
    frozen = {name:p for name,p in model.named_parameters() if not p.requires_grad}
    assert len(parameters) == 584 and all(p.dtype == torch.float32 for p in parameters.values())
    assert all(p.dtype == torch.bfloat16 for p in frozen.values())
    torch.save({name:p.detach().clone() for name,p in parameters.items()},root/'initial_adapters.pt')
    model.eval()
    with torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16):
        initial_loss = model(**inputs,use_cache=False).loss.item()
    model.train()
    with torch.autocast('cpu',dtype=torch.bfloat16):
        loss = model(**inputs,use_cache=False).loss
    loss.backward()
    assert all(p.grad is not None for p in parameters.values())
    assert all(p.grad is None for p in frozen.values())
    assert all(bool(torch.isfinite(p.grad).all()) for p in parameters.values())
    optimizer = torch.optim.AdamW(list(parameters.values()),lr=1e-4,betas=(0.9,0.999),eps=1e-8,weight_decay=0.01)
    optimizer.step()
    model.eval()
    with torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16):
        after_loss = model(**inputs,use_cache=False).loss.item()
    torch.save({'gradients':{name:p.grad for name,p in parameters.items()},
                'updated':{name:p.detach() for name,p in parameters.items()}},root/'cpu_step.pt')
    report = {'passed':after_loss < initial_loss,'npu_executions':0,
              'scope':'Actual full RDT2-VQ, corrected single PEFT registration, BF16 frozen base, FP32 adapters, BF16 autocast',
              'peft_version':peft.__version__,'transformers_version':transformers.__version__,
              'trainable_tensors':len(parameters),'trainable_parameters':sum(p.numel() for p in parameters.values()),
              'vision_tensors':sum(name.startswith('visual.') for name in parameters),'language_tensors':sum(name.startswith('model.') for name in parameters),
              'initial_eval_loss':initial_loss,'training_loss':loss.item(),'after_one_step_eval_loss':after_loss,
              'all_adapter_gradients_present':True,'frozen_gradients_absent':True,
              'initial_adapters_sha256':hashlib.file_digest((root/'initial_adapters.pt').open('rb'),'sha256').hexdigest()}
    (root/'result.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    assert report['passed']


if __name__ == '__main__':
    main()
