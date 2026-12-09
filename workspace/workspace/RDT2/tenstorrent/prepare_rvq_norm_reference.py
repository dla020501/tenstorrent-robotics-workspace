"""Original CPU GroupNorm inputs/statistics for diagnosing strict RVQ differences."""
import hashlib
import json
import struct
from functools import partial
from pathlib import Path
from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
from safetensors.torch import load_model
from vqvae.models.multivqvae import MultiVQVAE


def record_norm(records,case,name,module,inputs,output):
    x=inputs[0].detach().contiguous();channels,time=x.shape[1:]
    assert x.shape[0]==module.num_groups==1
    expected,mean,rstd=torch.native_group_norm(x,module.weight,module.bias,1,channels,time,1,module.eps)
    assert torch.equal(expected,output),name
    records.append({'name':name,'case':case,'input':x.clone(),'weight':module.weight.detach().clone(),
        'bias':module.bias.detach().clone(),'mean':mean.clone(),'rstd':rstd.clone(),'output':expected.clone()})


def main():
    torch.set_num_threads(4)
    base=Path('/data/s2/minseok/rdt2-assets');root=base/'evidence/rvq_norm_arithmetic_audit';root.mkdir(exist_ok=True)
    reference=base/'evidence/rvq_encode_reference/evidence.pt'
    fixture=torch.load(reference,weights_only=True,mmap=True)
    model=MultiVQVAE(**fixture['config']).eval().requires_grad_(False)
    checkpoint=base/'rvq/model.safetensors';load_model(model,str(checkpoint),strict=True,device='cpu')
    records=[]
    with torch.no_grad():
        for case in fixture['cases']:
            handles=[module.register_forward_hook(partial(record_norm,records,case['name'],name))
                for name,module in model.named_modules() if '.encoder.' in name and isinstance(module,torch.nn.GroupNorm)]
            ids=model.encode(case['actions']);assert torch.equal(ids,case['ids']),case['name']
            for handle in handles:handle.remove()
            print(case['name'],len(records),flush=True)
    torch.save(records,root/'reference.pt')
    with (root/'norm_inputs.bin').open('wb') as stream:
        stream.write(struct.pack('<I',len(records)))
        for record in records:
            channels,time=record['input'].shape[1:];stream.write(struct.pack('<II',channels,time))
            for field in ['input','weight','bias','mean','rstd','output']:
                stream.write(record[field].float().contiguous().numpy().tobytes())
    files=[Path(__file__),reference,checkpoint,
        Path('/opt/venvs/metal/lib/python3.12/site-packages/torch/include/ATen/native/cpu/moments_utils.h'),
        *sorted(Path('vqvae/models').rglob('*.py'))]
    report={'passed':True,'scope':__doc__,'cpu_process_npu_access_denied':True,'npu_executions':0,
        'cases':len(fixture['cases']),'groupnorms':len(records),'original_encoder_ids_bitwise_equal':True,
        'all_original_groupnorm_outputs_replayed_bitwise_equal':True,
        'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in files}}
    (root/'reference_result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
