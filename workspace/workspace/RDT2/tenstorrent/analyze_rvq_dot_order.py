"""CPU-only comparison of FP32 dot accumulation orders at original RVQ inputs."""
import hashlib
import json
from pathlib import Path
from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch


def dot(products,lanes,interleaved,fused,reduction):
    order=torch.arange(32).reshape(-1,lanes) if interleaved else torch.arange(32).reshape(lanes,-1).T
    partial=torch.zeros((*products.shape[:-1],lanes))
    for indices in order:
        values=products[...,indices]
        partial=(partial.double()+values).float() if fused else partial+values.float()
    if reduction=='sequential':
        total=partial[...,0]
        for index in range(1,lanes):total=total+partial[...,index]
        return total
    while partial.shape[-1]>1:
        size=partial.shape[-1]//2
        partial=(partial[...,:size]+partial[...,size:] if reduction=='halves' else
            partial[...,::2]+partial[...,1::2])
    return partial[...,0]


def main():
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/rvq_encoder_arithmetic_audit')
    vectors=torch.load(root/'original_quantizer_vectors.pt',weights_only=True,mmap=True)
    reports={}
    for item in vectors:
        query,weights=item['query'],item['weights'];original=item['original_product']
        products=query.double()[:,None,:]*weights.double()[None,:,:]
        q2=query.square().sum(-1,keepdim=True);w2=weights.square().sum(-1)
        ids=(q2-2*original+w2).argmin(-1)
        for lanes in [1,2,4,8,16,32]:
            for interleaved in [True,False]:
                for fused in [True,False]:
                    for reduction in ['sequential','halves','adjacent']:
                        name=f'{lanes}_{interleaved}_{fused}_{reduction}'
                        actual=dot(products,lanes,interleaved,fused,reduction)
                        record=reports.setdefault(name,{'exact_products':0,'products':0,'id_failures':[]})
                        record['exact_products']+=int((actual==original).sum());record['products']+=actual.numel()
                        chosen=(q2-2*actual+w2).argmin(-1)
                        if not torch.equal(chosen,ids):record['id_failures'].append({'case':item['case'],
                            'quantizer':item['quantizer'],'original':ids.tolist(),'actual':chosen.tolist()})
        print(item['case'],item['quantizer'],flush=True)
    for record in reports.values():record['exact_fraction']=record['exact_products']/record['products']
    ranked=sorted(reports,key=lambda key:(len(reports[key]['id_failures']),-reports[key]['exact_fraction']))
    report={'audit_completed':True,'scope':__doc__,'npu_executions':0,
        'original_oracle_vectors':len(vectors),'ranked_orders':ranked,'orders':reports,
        'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in
            [Path(__file__),root/'original_quantizer_vectors.pt']}}
    (root/'dot_orders.json').write_text(json.dumps(report,indent=2)+'\n')
    print([(name,len(reports[name]['id_failures']),reports[name]['exact_fraction']) for name in ranked[:12]],flush=True)


if __name__=='__main__':main()
