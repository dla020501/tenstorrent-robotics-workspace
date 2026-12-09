"""Original decoder-layer FP32 VJPs at real recorded inputs promoted to FP32.

Independent local CPU oracle, not the complete image-conditioned VQ graph.
"""
import hashlib
import json
from pathlib import Path
from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
from safetensors import safe_open
from torch.nn.attention import SDPBackend,sdpa_kernel
from transformers import Qwen2_5_VLConfig
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLDecoderLayer
from tenstorrent.qwen_metadata import prepare_metadata


def main():
    torch.set_num_threads(4);torch.manual_seed(20261105)
    assets=Path('/data/s2/minseok/rdt2-assets');source=assets/'rdt2_vq'
    root=assets/'evidence/qwen_language_block_fp32_reference';root.mkdir(exist_ok=True)
    real=torch.load(assets/'evidence/qwen_language_reference/evidence.pt',weights_only=True,mmap=True)
    config=Qwen2_5_VLConfig.from_pretrained(source,local_files_only=True);config.text_config._attn_implementation='sdpa'
    metadata,_=prepare_metadata(config,real['raw_inputs'],language_dtype=torch.float32)
    index=json.loads((source/'model.safetensors.index.json').read_text())['weight_map'];prefix='model.layers.0.';weights={}
    for shard in sorted({v for k,v in index.items() if k.startswith(prefix)}):
        with safe_open(source/shard,framework='pt',device='cpu') as stream:
            for name in stream.keys():
                if name.startswith(prefix):weights[name.removeprefix(prefix)]=stream.get_tensor(name).float()
    block=Qwen2_5_VLDecoderLayer(config.text_config,0).float().eval()
    block.load_state_dict(weights,strict=True,assign=True)
    length=real['inputs_embeds'].shape[-2];assert length==404
    x=torch.nn.functional.pad(real['inputs_embeds'].float(),(0,0,0,416-length)).requires_grad_()
    cos=torch.nn.functional.pad(metadata['cos'],(0,0,0,416-length),value=1)
    sin=torch.nn.functional.pad(metadata['sin'],(0,0,0,416-length))
    mask=torch.ones(416,416,dtype=torch.bool).tril() & (torch.arange(416)<length)
    seed=torch.randn_like(x)/64;seed[:,length:]=0
    with sdpa_kernel(SDPBackend.MATH):
        y=block(x,attention_mask=mask[None,None],position_embeddings=(cos,sin));y.backward(seed)
    gradients={prefix+n:p.grad.detach() for n,p in block.named_parameters()}
    assert len(gradients)==12 and all(torch.isfinite(v).all() for v in gradients.values())
    torch.save({'input':x.detach(),'expected':y.detach(),'seed':seed,'input_grad':x.grad,
        'gradients':gradients,'metadata':metadata},root/'evidence.pt')
    paths=[Path(__file__),Path('tenstorrent/qwen_metadata.py'),source/'config.json',source/'model.safetensors.index.json']
    report={'passed':True,'scope':__doc__,'npu_executions':0,'gradient_tensors':12,'dtype':'float32',
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        'full_vq_gradient_gate_claimed':False}
    (root/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
