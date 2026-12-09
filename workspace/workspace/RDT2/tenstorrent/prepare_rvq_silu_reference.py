"""CPU-only original SiLU values at all saved original encoder norm outputs."""
import hashlib
import json
import struct
from pathlib import Path
from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
import torch.nn.functional as F


def main():
    torch.set_num_threads(4)
    base=Path('/data/s2/minseok/rdt2-assets/evidence');source=base/'rvq_norm_arithmetic_audit'
    assert json.loads((source/'reference_result.json').read_text())['passed']
    root=base/'rvq_silu_arithmetic_audit';root.mkdir(exist_ok=True)
    norms=torch.load(source/'reference.pt',weights_only=True,mmap=True)
    records=[{'case':r['case'],'name':r['name'],'input':r['output'].clone(),'output':F.silu(r['output'])} for r in norms]
    torch.save(records,root/'reference.pt')
    with (root/'silu_inputs.bin').open('wb') as stream:
        stream.write(struct.pack('<I',len(records)))
        for r in records:
            stream.write(struct.pack('<I',r['input'].numel()))
            for field in ['input','output']:stream.write(r[field].contiguous().numpy().tobytes())
    paths=[Path(__file__),source/'reference.pt',source/'reference_result.json']
    report={'passed':True,'scope':__doc__,'cpu_process_npu_access_denied':True,'npu_executions':0,
        'cases':len(records),'values':sum(r['input'].numel() for r in records),
        'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths}}
    (root/'reference_result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
