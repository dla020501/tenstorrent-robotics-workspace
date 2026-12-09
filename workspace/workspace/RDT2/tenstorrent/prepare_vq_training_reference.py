"""Original full RDT2-VQ loss and causal supervised-logit gradient on CPU."""
import hashlib
import json
from pathlib import Path

from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
from transformers import Qwen2_5_VLForConditionalGeneration
from tenstorrent.qwen_metadata import prepare_metadata


def main():
    torch.set_num_threads(4)
    root = Path('/data/s2/minseok/rdt2-assets/evidence')
    sample = torch.load(root/'vq_training_inputs/evidence.pt',weights_only=True)['samples'][0]
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained('/data/s2/minseok/rdt2-assets/rdt2_vq',
        local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').eval().requires_grad_(False)
    with torch.no_grad():
        result = model(**sample['inputs'],use_cache=False,output_hidden_states=True)
    labels = sample['inputs']['labels'][0,1:]
    indices = torch.where(labels != -100)[0]
    targets = labels[indices]
    logits = result.logits[:,indices].detach().requires_grad_()
    loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1,model.config.text_config.vocab_size),targets)
    torch.testing.assert_close(loss,result.loss,atol=1e-6,rtol=1e-6)
    loss.backward()
    text_metadata,_ = prepare_metadata(model.config,sample['inputs'])
    output = root/'vq_training_reference'
    output.mkdir(exist_ok=True)
    torch.save({'sample_key':sample['key'],'raw_inputs':sample['inputs'],'loss':result.loss,
                'indices':indices,'targets':targets,'logits':logits.detach(),'logit_grad':logits.grad,
                'hidden_states':result.hidden_states[-1],'text_metadata':text_metadata},output/'evidence.pt')
    report = {'passed':True,'npu_executions':0,'scope':'Original full checkpoint with original collator labels and shifted FP32 cross entropy',
              'sample_key':sample['key'],'sequence_length':sample['inputs']['input_ids'].shape[-1],
              'supervised_tokens':indices.numel(),'loss':result.loss.item(),
              'evidence_sha256':hashlib.file_digest((output/'evidence.pt').open('rb'),'sha256').hexdigest()}
    (output/'result.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
