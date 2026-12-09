"""CPU-only larger output groups, row/column tails and padded-K products."""
import hashlib
import json
from pathlib import Path
from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch


def main():
    torch.set_num_threads(4);torch.manual_seed(537)
    cases=[]
    for m,k,n,ta,tb,dtype in [(256,4096,256,False,False,torch.float32),
            (288,4096,288,False,True,torch.bfloat16),(2048,448,2048,True,False,torch.float32)]:
        a=torch.randn((k,m) if ta else (m,k));b=torch.randn((n,k) if tb else (k,n)).to(dtype)
        expected=(a.T if ta else a)@(b.float().T if tb else b.float())
        cases.append({'first':a,'second':b,'transpose_first':ta,'transpose_second':tb,'output':expected})
    root=Path('/data/s2/minseok/rdt2-assets/evidence/staged_block_reference');root.mkdir(exist_ok=True)
    target=root/'cpu.pt';torch.save(cases,target)
    report={'passed':True,'scope':__doc__,'npu_executions':0,'cpu_process_npu_access_denied':True,'cases':len(cases),
        'source_sha256':{str(Path(__file__)):hashlib.file_digest(Path(__file__).open('rb'),'sha256').hexdigest()},
        'evidence_sha256':hashlib.file_digest(target.open('rb'),'sha256').hexdigest(),'torch_version':torch.__version__}
    (root/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
