"""Native ordered FP32 RVQ primitive at 81 independent original CPU inputs."""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'

import torch
import ttnn
from tenstorrent.rvq_ordered_distance import ordered_distance
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    base=Path('/data/s2/minseok/rdt2-assets/evidence');reference=base/'rvq_encoder_arithmetic_audit'
    host=json.loads((reference/'scalar_host_result.json').read_text());assert host['passed']
    assert all(hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()==h for p,h in host['source_sha256'].items())
    vectors=torch.load(reference/'original_quantizer_vectors.pt',weights_only=True,mmap=True)
    root=base/'rvq_ordered_distance_device';root.mkdir(exist_ok=True)
    paths=[Path(__file__),Path('tenstorrent/rvq_ordered_distance.py'),
        *sorted(Path('tenstorrent/kernels/rvq').glob('*')),reference/'original_quantizer_vectors.pt',reference/'scalar_host_result.json']
    report={'passed':False,'pid':os.getpid(),'scope':__doc__,'restricted_pci_device':5,'cases':[],
        'arithmetic':'NPU worker dataflow RISC-V scalar FP32; no CPU arithmetic fallback',
        'thresholds':'All normalized vectors, dot products, distances and argmin IDs bitwise equal',
        'complete_rvq_encoder_qualification_claimed':False,
        'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths}}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    start=time.monotonic();device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),physical_device_ids=[0])
    try:
        report['opened_device_files']=device_handles();assert report['opened_device_files']==[5]
        for index,item in enumerate(vectors):
            report['stage']=f'ordered distance case {index+1}/{len(vectors)}';result.write_text(json.dumps(report,indent=2))
            tensors=[ttnn.from_torch(item[name].reshape(1,1,*item[name].shape),dtype=ttnn.float32,
                layout=ttnn.ROW_MAJOR_LAYOUT,device=device) for name in ['raw_query','raw_weights']]
            native=ordered_distance(*tensors);query,weights=item['query'],item['weights']
            expected={'normalized_query':query,'normalized_books':weights,'products':item['original_product'],
                'distances':query.square().sum(-1,keepdim=True)-2*item['original_product']+weights.square().sum(-1)}
            actual={name:ttnn.to_torch(value).reshape_as(expected[name]) for name,value in native.items()}
            failures={name:int((actual[name].contiguous().view(torch.int32)!=value.contiguous().view(torch.int32)).sum())
                for name,value in expected.items()}
            selected=ttnn.argmax(ttnn.neg(native['distances']),dim=-1,keepdim=True)
            native_ids=ttnn.to_torch(selected).reshape(3).long()
            record={'case':item['case'],'quantizer':item['quantizer'],'bitwise_failures':failures,
                'ids_exact':torch.equal(native_ids,expected['distances'].argmin(-1))}
            report['cases'].append(record)
            if any(failures.values()) or not record['ids_exact']:
                torch.save({'actual':actual,'expected':expected,'native_ids':native_ids},root/'failed_case.pt')
                result.write_text(json.dumps(report,indent=2));assert False,record
            if index%16==0:print(record,flush=True)
        report['passed']=len(report['cases'])==81;report['stage']='complete'
    finally:
        ttnn.close_mesh_device(device);report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')
    print('passed',report['passed'],report['device_session_seconds'],flush=True);assert report['passed']


if __name__=='__main__':main()
