"""CPU-only original convolution geometries for native-library dispatch tracing."""
import hashlib
import json
from pathlib import Path

from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
import torch.nn.functional as F
from safetensors import safe_open


def main():
    torch.set_num_threads(4)
    base=Path('/data/s2/minseok/rdt2-assets');root=base/'evidence/rvq_affine_arithmetic_audit'
    records=torch.load(root/'reference.pt',weights_only=True,mmap=True)
    results=[]
    with safe_open(base/'rvq/model.safetensors',framework='pt') as stream:
        selected={}
        for record in records:
            if record['case']!=records[0]['case'] or record['kind']!='conv':continue
            weight=stream.get_tensor(record['name']+'.weight')
            key=(record['output'].shape[-1],*weight.shape)
            if key not in selected:selected[key]=record
        for record in selected.values():
            rows=record['output'].shape[-1]
            weight=stream.get_tensor(record['name']+'.weight');bias=stream.get_tensor(record['name']+'.bias')
            n,c,width=weight.shape;k=c*width
            patches=F.pad(record['input'],(record['padding'],record['padding']))[0].unfold(-1,width,record['stride'])
            cols=patches.permute(1,0,2).reshape(rows,k).T.contiguous().T
            out=torch.empty(n,rows).T
            print('DISPATCH',record['name'],[rows,n,k],flush=True)
            with torch.backends.mkl.verbose(torch.backends.mkl.VERBOSE_ON):
                torch.addmm(bias,cols,weight.reshape(n,k).T,out=out)
            expected=record['output'][0].T
            exact=torch.equal(out.contiguous().view(torch.uint8),expected.contiguous().view(torch.uint8))
            results.append({'name':record['name'],'shape':[rows,n,k],'original_conv_outputs_bitwise_exact':exact})
            assert exact,results[-1]
    paths=[Path(__file__),root/'reference.pt',base/'rvq/model.safetensors']
    report={'passed':True,'scope':__doc__,'cpu_process_npu_access_denied':True,'npu_executions':0,
            'records':results,'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths}}
    (root/'conv_dispatch.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
