"""CPU-only original FP32 products for native tile/orientation boundary checks."""
import hashlib
import json
from pathlib import Path
from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch


def main():
    torch.set_num_threads(4);torch.manual_seed(536)
    cases=[]
    for m,k,n in [(32,64,96),(64,64,64),(32,64,128)]:
        for ta,tb in [(False,False),(False,True),(True,False),(True,True)]:
            first=torch.randn((k,m) if ta else (m,k))
            second=torch.randn((n,k) if tb else (k,n))
            expected=(first.T if ta else first)@(second.T if tb else second)
            cases.append({'first':first,'second':second,'transpose_first':ta,'transpose_second':tb,'output':expected})
    for dtype in [torch.bfloat16,torch.float32]:
        first=torch.randn(32,64).bfloat16();second=torch.randn(64,32).to(dtype)
        cases.append({'first':first,'second':second,'transpose_first':False,'transpose_second':False,
            'output':first.float()@second.float()})
    root=Path('/data/s2/minseok/rdt2-assets/evidence/bilateral_matmul_reference');root.mkdir(exist_ok=True)
    target=root/'cpu.pt';torch.save(cases,target)
    report={'passed':True,'scope':__doc__,'cpu_process_npu_access_denied':True,'npu_executions':0,'cases':len(cases),
        'source_sha256':{str(Path(__file__)):hashlib.file_digest(Path(__file__).open('rb'),'sha256').hexdigest()},
        'evidence_sha256':hashlib.file_digest(target.open('rb'),'sha256').hexdigest(),'torch_version':torch.__version__}
    (root/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
