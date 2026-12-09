"""Native six-row CNN checks against every captured original CPU output."""
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'
os.environ['TT_METAL_WATCHER']='1'

import torch
import ttnn
from safetensors import safe_open
from tenstorrent.rvq_ordered_conv_pst import conv6
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    base=Path('/data/s2/minseok/rdt2-assets');reference=base/'evidence/rvq_affine_arithmetic_audit'
    assert json.loads((reference/'reference_result.json').read_text())['passed']
    audit=json.loads((reference/'conv_order_cpu_validation.json').read_text())
    assert audit['three_and_six_row_records']==audit['three_and_six_row_records_passed']==270
    data=[r for r in torch.load(reference/'reference.pt',weights_only=True,mmap=True)
          if r['kind']=='conv' and r['output'].shape[-1]==6]
    assert len(data)==162
    root=base/'evidence/rvq_ordered_conv_pst_device';root.mkdir(exist_ok=True)
    paths=[Path(__file__),Path('tenstorrent/rvq_ordered_conv_pst.py'),
        Path('tenstorrent/kernels/rvq/ordered_conv_pst.cpp')]
    source=root/'source';source.mkdir(exist_ok=True)
    for p in paths:shutil.copyfile(p,source/p.name)
    checkpoint=base/'rvq/model.safetensors'
    paths.extend([checkpoint,reference/'reference.pt',reference/'reference_result.json',
                  reference/'conv_order_cpu_validation.json'])
    report={'passed':False,'scope':__doc__,'pid':os.getpid(),'restricted_pci_device':5,'cases':[],
        'production_codec_changed':False,'required':'Every original CPU convolution output bitwise exact',
        'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths}}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    start=time.monotonic();device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),physical_device_ids=[0])
    try:
        report['opened_device_files']=device_handles();assert report['opened_device_files']==[5]
        with safe_open(checkpoint,framework='pt',device='cpu') as stream:
            for index,case in enumerate(data):
                weight=stream.get_tensor(case['name']+'.weight').float();bias=stream.get_tensor(case['name']+'.bias').float()
                n,c,width=weight.shape;length=case['input'].shape[-1];native=[]
                for value in [case['input'].transpose(1,2).reshape(1,1,length,c),
                              weight.reshape(1,1,n,c*width),bias.reshape(1,1,1,n)]:
                    native.append(ttnn.from_torch(value.contiguous(),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device))
                report['stage']=f'{index+1}/{len(data)}: '+case['name'];result.write_text(json.dumps(report,indent=2))
                output=conv6(*native,case['stride'],case['padding'])
                actual=ttnn.to_torch(output).reshape(1,6,n).transpose(1,2).contiguous()
                expected=case['output'].contiguous()
                equal=int((actual.view(torch.int32)==expected.view(torch.int32)).sum())
                record={'case':case['case'],'name':case['name'],'outputs':actual.numel(),'bitwise_equal_outputs':equal,
                    'maximum_absolute_error':float((actual-expected).abs().max())}
                report['cases'].append(record);result.write_text(json.dumps(report,indent=2))
                print(json.dumps(record),flush=True)
                assert equal==actual.numel(),record
                for tensor in [output,*native]:ttnn.deallocate(tensor)
        report['passed']=True;report['stage']='complete';report['output_values']=sum(r['outputs'] for r in report['cases'])
    finally:
        ttnn.close_mesh_device(device);report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
