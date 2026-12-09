"""CPU-only exhaustive finite BF16 split reference; no model gate replaced."""
import hashlib
import json
from pathlib import Path
from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch


def main():
    torch.set_num_threads(4);torch.set_flush_denormal(False)
    words=torch.arange(65536,dtype=torch.int32)
    words=words[((words>>7)&255)!=255]
    assert len(words)==65280
    words=torch.nn.functional.pad(words,(0,256))
    values=(words<<16).view(torch.float32).bfloat16()
    high=((words&0xFFF0)<<16).view(torch.float32).bfloat16()
    low=(values.float()-high.float()).bfloat16()
    low_words=low.view(torch.int16).to(torch.int32)&65535
    low_words=torch.where((words&15)==0,words&0x8000,low_words)
    low=(low_words<<16).view(torch.float32).bfloat16()
    assert torch.equal(high.float()+low.float(),values.float())
    root=Path('/data/s2/minseok/rdt2-assets/evidence/mantissa_split_reference');root.mkdir(exist_ok=True)
    torch.save({'input':values.reshape(1,1,256,256),'high':high.reshape(1,1,256,256),
                'low':low.reshape(1,1,256,256)},root/'evidence.pt')
    report={'passed':True,'scope':__doc__,'cpu_process_npu_access_denied':True,'npu_executions':0,
            'finite_bf16_bit_patterns':65280,'padding_zeros':256,'source_sha256':{
                str(Path(__file__)):hashlib.file_digest(Path(__file__).open('rb'),'sha256').hexdigest()}}
    (root/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
