"""CPU-only audit of cancellation in the original RVQ distance expression."""
import hashlib
import json
from pathlib import Path
from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
import torch.nn.functional as F
from safetensors.torch import load_model
from vqvae.models.multivqvae import MultiVQVAE,select_act_dim


def main():
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence')
    fixture=torch.load(root/'rvq_encode_reference/evidence.pt',weights_only=True)
    source=Path('/data/s2/minseok/rdt2-assets/rvq')
    model=MultiVQVAE(**fixture['config']).eval().requires_grad_(False)
    load_model(model,str(source/'model.safetensors'),strict=True,device='cpu')
    cases=[]
    with torch.no_grad():
        for case in fixture['cases']:
            ids=[]
            for kind,count in [('pos',6),('rot',2),('grip',1)]:
                component=getattr(model,kind+'_vqvae')
                residual=component.encoder(select_act_dim(case['actions'],kind).transpose(1,2)).transpose(1,2).reshape(3,256)
                selected=[]
                for quantizer in component.vq.quantizers:
                    query=F.normalize(quantizer.in_proj(residual));weights=F.normalize(quantizer.weight)
                    distances=(query[:,None,:]-weights[None,:,:]).square().sum(-1)
                    chosen=distances.argmin(-1);selected.append(chosen)
                    residual=residual-quantizer.decode(chosen)
                ids.append(torch.stack(selected,-1).reshape(1,3*count))
            actual=torch.cat(ids,-1);expected=case['ids']
            cases.append({'name':case['name'],'stable_ids':actual[0].tolist(),'original_ids':expected[0].tolist(),
                'matching_ids':int((actual==expected).sum()),'all_ids_match':torch.equal(actual,expected)})
    report={'audit_completed':True,'npu_executions':0,'scope':__doc__,
        'cases':cases,'all_original_ids_preserved':all(c['all_ids_match'] for c in cases),
        'interpretation':'A mathematically equivalent distance can change FP32 argmin labels. Do not treat nearest-code accuracy and exact original-token compatibility as interchangeable.',
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),source/'config.json']}}
    (root/'rvq_encode_reference/distance_precision.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
