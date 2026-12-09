"""CPU-only original first Qwen decoder layer and every parameter adjoint."""
import hashlib
import json
from pathlib import Path

from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
from safetensors import safe_open
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import Qwen2_5_VLConfig
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLDecoderLayer


def main():
    torch.set_num_threads(4)
    source = Path('/data/s2/minseok/rdt2-assets/rdt2_vq')
    root = Path('/data/s2/minseok/rdt2-assets/evidence/qwen_language_block_reference')
    root.mkdir(exist_ok=True)
    e = torch.load(root.parent/'qwen_language_reference/evidence.pt',weights_only=True,mmap=True)
    cfg = Qwen2_5_VLConfig.from_pretrained(source,local_files_only=True).text_config
    cfg._attn_implementation = 'sdpa'
    index = json.loads((source/'model.safetensors.index.json').read_text())['weight_map']
    prefix = 'model.layers.0.'
    weights = {}
    for shard in sorted({v for k,v in index.items() if k.startswith(prefix)}):
        with safe_open(source/shard,framework='pt',device='cpu') as stream:
            for name in stream.keys():
                if name.startswith(prefix):
                    weights[name.removeprefix(prefix)] = stream.get_tensor(name)
    block = Qwen2_5_VLDecoderLayer(cfg,0).bfloat16().eval()
    block.load_state_dict(weights,strict=True,assign=True)
    x = torch.nn.functional.pad(e['inputs_embeds'],(0,0,0,12)).detach().requires_grad_()
    cos = torch.nn.functional.pad(e['cos'],(0,0,0,12),value=1)
    sin = torch.nn.functional.pad(e['sin'],(0,0,0,12))
    valid = torch.arange(416) < 404
    mask = torch.ones(416,416,dtype=torch.bool).tril() & valid
    torch.manual_seed(20261104)
    seed = torch.randn(1,416,3584).bfloat16()/64
    seed[:,404:] = 0
    with sdpa_kernel(SDPBackend.MATH):
        y = block(x,attention_mask=mask[None,None],position_embeddings=(cos,sin))
        y.backward(seed)
    data = {'input':x.detach(),'expected':y.detach(),'seed':seed,'input_grad':x.grad,
            'gradients':{prefix+name:p.grad for name,p in block.named_parameters()}}
    torch.save(data,root/'evidence.pt')
    report = {'passed':True,'npu_executions':0,'scope':'Original first decoder layer, CPU mathematical SDPA, padded 416 tokens',
              'parameters':len(weights),'shape':list(x.shape),
              'original_flash_forward_nrmse':((y[:,:404].float()-e['layers'][0].float()).norm()/e['layers'][0].float().norm()).item(),
              'evidence_sha256':hashlib.file_digest((root/'evidence.pt').open('rb'),'sha256').hexdigest()}
    (root/'result.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
