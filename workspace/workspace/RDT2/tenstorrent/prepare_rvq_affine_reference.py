"""CPU-only actual convolution/quantizer projection inputs from all nine RVQ cases."""
import hashlib
import json
from collections import Counter
from functools import partial
from pathlib import Path
from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
from safetensors.torch import load_model
from vqvae.models.multivqvae import MultiVQVAE


def record_affine(records,case,name,module,inputs,output):
    record={'case':case,'name':name,'input':inputs[0].detach().contiguous().clone(),
        'output':output.detach().contiguous().clone(),'kind':'conv' if isinstance(module,torch.nn.Conv1d) else 'linear'}
    if record['kind']=='conv':record.update(stride=module.stride[0],padding=module.padding[0],groups=module.groups,dilation=module.dilation[0])
    records.append(record)


def main():
    torch.set_num_threads(4)
    base=Path('/data/s2/minseok/rdt2-assets');root=base/'evidence/rvq_affine_arithmetic_audit';root.mkdir(exist_ok=True)
    source=base/'evidence/rvq_encode_reference/evidence.pt';fixture=torch.load(source,weights_only=True,mmap=True)
    model=MultiVQVAE(**fixture['config']).eval().requires_grad_(False)
    checkpoint=base/'rvq/model.safetensors';load_model(model,str(checkpoint),strict=True,device='cpu')
    records=[]
    with torch.no_grad():
        for case in fixture['cases']:
            handles=[module.register_forward_hook(partial(record_affine,records,case['name'],name))
                for name,module in model.named_modules() if
                ('.encoder.' in name and isinstance(module,torch.nn.Conv1d)) or
                ('.vq.quantizers.' in name and isinstance(module,torch.nn.Linear))]
            ids=model.encode(case['actions']);assert torch.equal(ids,case['ids']),case['name']
            for handle in handles:handle.remove()
            print(case['name'],len(records),flush=True)
    torch.save(records,root/'reference.pt')
    paths=[Path(__file__),source,checkpoint,*sorted(Path('vqvae/models').rglob('*.py'))]
    report={'passed':True,'scope':__doc__,'cpu_process_npu_access_denied':True,'npu_executions':0,
        'original_encoder_ids_bitwise_equal':True,'cases':len(fixture['cases']),'records':len(records),
        'record_kinds':dict(Counter(r['kind'] for r in records)),
        'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths}}
    (root/'reference_result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
