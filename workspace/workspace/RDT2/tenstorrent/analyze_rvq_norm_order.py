"""CPU-only FP32 sum and L2-normalization orders for original RVQ vectors."""
import hashlib
import json
from pathlib import Path
from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
from tenstorrent.analyze_rvq_dot_order import dot


def main():
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/rvq_encoder_arithmetic_audit')
    source=root/'original_quantizer_vectors.pt';vectors=torch.load(source,weights_only=True,mmap=True)
    books={item['quantizer']:item for item in vectors}
    values=torch.cat([item['raw_weights'] for item in books.values()]+[item['raw_query'] for item in vectors])
    normalized=torch.cat([item['weights'] for item in books.values()]+[item['query'] for item in vectors])
    assert torch.equal(torch.nn.functional.normalize(values),normalized)
    products=values.double().square();expected_sum=values.square().sum(-1);expected_norm=values.norm(dim=-1)
    reports={}
    for lanes in [1,2,4,8,16,32]:
        for interleaved in [True,False]:
            for fused in [True,False]:
                for reduction in ['sequential','halves','adjacent']:
                    squared=dot(products,lanes,interleaved,fused,reduction)
                    # Float64 sqrt followed by FP32 rounding models correctly
                    # rounded scalar sqrt, unlike Torch's vector FP32 sqrt.
                    length=squared.double().sqrt().float()
                    actual=values/length[:,None].clamp_min(1e-12)
                    reports[f'{lanes}_{interleaved}_{fused}_{reduction}']={
                        'sum_exact_fraction':float((squared==expected_sum).double().mean()),
                        'norm_exact_fraction':float((length==expected_norm).double().mean()),
                        'normalized_exact_fraction':float((actual==normalized).double().mean())}
    ranked=sorted(reports,key=lambda name:-reports[name]['normalized_exact_fraction'])
    report={'audit_completed':True,'scope':__doc__,'npu_executions':0,'vector_rows':values.shape[0],
        'ranked_orders':ranked,'orders':reports,'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
            for p in [Path(__file__),Path('tenstorrent/analyze_rvq_dot_order.py'),source]}}
    (root/'norm_orders.json').write_text(json.dumps(report,indent=2)+'\n')
    print([(name,reports[name]) for name in ranked[:8]],flush=True)


if __name__=='__main__':main()
