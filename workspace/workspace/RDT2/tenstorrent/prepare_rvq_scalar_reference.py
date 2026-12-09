"""Independent original FP32 RVQ vector references and offline helper checks."""
import hashlib
import json
import struct
import subprocess
from pathlib import Path
from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch


def main():
    torch.set_num_threads(4)
    source=Path('/data/s2/minseok/rdt2-assets/evidence/rvq_encoder_arithmetic_audit/original_quantizer_vectors.pt')
    root=source.parent;vectors=torch.load(source,weights_only=True,mmap=True)
    with (root/'scalar_inputs.bin').open('wb') as stream:
        stream.write(struct.pack('<I',len(vectors)))
        for item in vectors:
            query,weights=item['query'],item['weights']
            distance=query.square().sum(-1,keepdim=True)-2*item['original_product']+weights.square().sum(-1)
            for value in [item['raw_query'],item['raw_weights'],query,weights,item['original_product'],distance]:
                stream.write(value.contiguous().numpy().tobytes())
    harness=Path('tenstorrent/verify_rvq_scalar_host.cpp').resolve()
    executable=root/'scalar_host_test'
    command=['g++','-std=c++17','-O3','-ffast-math','-fno-associative-math',str(harness),'-o',str(executable)]
    subprocess.run(command,check=True)
    completed=subprocess.run([str(executable)],cwd=root,check=True,capture_output=True,text=True)
    errors=json.loads(completed.stdout)
    files=[Path(__file__),harness,Path('tenstorrent/kernels/rvq/scalar_fp32.hpp'),source,root/'scalar_inputs.bin']
    report={'passed':True,'scope':__doc__,'npu_executions':0,'native_rvq_qualification_claimed':False,
        'host_helper_errors':errors,'sqrt_random_bit_pattern_draws':1000000,
        'sqrt_finite_positive_bit_patterns_checked':errors['sqrt_checked'],'compiler_command':command,
        'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in files}}
    (root/'scalar_host_result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
