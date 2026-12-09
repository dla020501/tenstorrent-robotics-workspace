"""Independent FP32 projection/VJP references at actual Qwen KV geometry."""
import hashlib
import json
from pathlib import Path
from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
from safetensors import safe_open


def main():
    torch.set_num_threads(4);torch.manual_seed(20261105)
    base=Path('/data/s2/minseok/rdt2-assets');source=base/'rdt2_vq'
    root=base/'evidence/split_matmul';root.mkdir(exist_ok=True)
    reference=base/'evidence/qwen_language_block_fp32_reference/evidence.pt'
    data=torch.load(reference,weights_only=True,mmap=True)
    index=json.loads((source/'model.safetensors.index.json').read_text())['weight_map']
    prefix='model.layers.0.self_attn.k_proj'
    paths=[source/index[prefix+suffix] for suffix in ['.weight','.bias']]
    with safe_open(paths[0],framework='pt',device='cpu') as stream:matrix=stream.get_tensor(prefix+'.weight')
    with safe_open(paths[1],framework='pt',device='cpu') as stream:bias=stream.get_tensor(prefix+'.bias').float()
    cases=[]
    for dtype in [torch.bfloat16,torch.float32]:
        x=data['input'].reshape(416,3584).clone().requires_grad_()
        weight=matrix.float()
        if dtype==torch.float32:weight=weight+torch.randn_like(weight)*1e-4
        weight.requires_grad_();b=bias.clone().requires_grad_()
        dy=torch.randn(416,512)/64
        output=torch.nn.functional.linear(x,weight,b);output.backward(dy)
        cases.append({'stored_weight_dtype':str(dtype),'input':x.detach(),'weight':weight.detach().to(dtype),
            'bias':b.detach(),'dy':dy,'output':output.detach(),'dx':x.grad,'dw':weight.grad,'db':b.grad})
    torch.save(cases,root/'cpu.pt')
    files=[Path(__file__),reference,source/'model.safetensors.index.json',*sorted(set(paths))]
    report={'passed':True,'scope':__doc__,'npu_executions':0,'cases':2,
        'shape':{'rows':416,'input_width':3584,'output_width':512},
        'fp32_weight_case':'Checkpoint values plus fixed seeded 1e-4 perturbation to cover non-BF16 visible weights.',
        'full_model_qualification_claimed':False,
        'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in files}}
    (root/'cpu_result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
