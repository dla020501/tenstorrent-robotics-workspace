"""Same-input CPU quantizer diagnostic on captured native CNN features.

This is a mixed-boundary attribution check, not the independent original
end-to-end oracle and not an inference/training fallback. Original encoder
ID/tap gates remain unchanged in verify_rvq_encode_device.
"""
import hashlib
import json
from pathlib import Path
from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
import torch.nn.functional as F
from safetensors.torch import load_model
from vqvae.models.multivqvae import MultiVQVAE


def main():
    torch.set_num_threads(4)
    base=Path('/data/s2/minseok/rdt2-assets');root=base/'evidence/rvq_ordered_quantizer_encode_device'
    fixture_path=base/'evidence/rvq_encode_reference/evidence.pt'
    fixture=torch.load(fixture_path,weights_only=True,mmap=True)
    native=torch.load(root/'evidence.pt',weights_only=True,mmap=True)
    native_trace=torch.load(root/'trace_first.pt',weights_only=True,mmap=True)['actual']
    model=MultiVQVAE(**fixture['config']).eval().requires_grad_(False)
    checkpoint=base/'rvq/model.safetensors';load_model(model,str(checkpoint),strict=True,device='cpu')
    records=[];boundaries={}
    with torch.no_grad():
        for case,original in zip(native,fixture['cases']):
            assert case['name']==original['name'];parts=[];strides={}
            for kind in ['pos','rot','grip']:
                # Original VQVAE.encode receives contiguous NCT encoder output,
                # then permutes/flattens to a noncontiguous [3,256] view.
                nct=case['encoder_features'][kind].reshape(1,3,256).transpose(1,2).contiguous()
                features=nct.permute(0,2,1).reshape(-1,256);strides[kind]=list(features.stride())
                ids=getattr(model,kind+'_vqvae').vq.encode(features)
                parts.append(ids.reshape(1,-1))
                if not records:
                    residual=features
                    for book,quantizer in enumerate(getattr(model,kind+'_vqvae').vq.quantizers):
                        prefix=f'{kind}_vqvae.vq.quantizers.{book}'
                        projected=quantizer.in_proj(residual)
                        query=F.normalize(projected);weights=F.normalize(quantizer.weight)
                        distances=query.square().sum(-1,keepdim=True)-2*(query@weights.T)+weights.square().sum(-1)
                        chosen=distances.argmin(-1)
                        assert torch.equal(chosen,ids[:,book])
                        residual=residual-quantizer.decode(chosen)
                        for suffix,value in [('in_proj',projected),('distances',distances),('residual',residual)]:
                            name=prefix+'.'+suffix;actual=native_trace[name].reshape_as(value)
                            equal=int((actual.contiguous().view(torch.int32)==value.contiguous().view(torch.int32)).sum())
                            boundaries[name]={'values':value.numel(),'bitwise_equal_values':equal,
                                'maximum_absolute_error':float((actual-value).abs().max())}
            local=torch.cat(parts,dim=1)
            records.append({'name':case['name'],'same_native_feature_cpu_quantizer_ids_exact':torch.equal(local,case['ids']),
                'cpu_quantizer_ids':local[0].tolist(),'native_ids':case['ids'][0].tolist(),
                'same_native_feature_cpu_quantizer_matches_original_ids':torch.equal(local,original['ids']),
                'original_ids':original['ids'][0].tolist(),'original_projection_input_strides':strides})
            print(json.dumps(records[-1]),flush=True)
    paths=[Path(__file__),fixture_path,root/'evidence.pt',checkpoint,*sorted(Path('vqvae/models').rglob('*.py'))]
    report={'diagnostic_completed':True,'scope':__doc__,'cpu_process_npu_access_denied':True,'npu_executions':0,
        'same_native_feature_quantizer_passed':all(r['same_native_feature_cpu_quantizer_ids_exact'] for r in records),
        'first_case_quantizer_boundaries':boundaries,
        'first_case_quantizer_boundaries_bitwise_exact':all(v['values']==v['bitwise_equal_values'] for v in boundaries.values()),
        'original_end_to_end_qualification_claimed':False,'original_gates_waived':False,'cases':records,
        'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths}}
    (root/'same_input_quantizer_diagnostic.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
