"""Native SiLU bitwise comparison at all 351 original RVQ activation inputs."""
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
from tenstorrent.rvq_ordered_silu import silu
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    base=Path('/data/s2/minseok/rdt2-assets/evidence');reference=base/'rvq_silu_arithmetic_audit'
    assert json.loads((reference/'reference_result.json').read_text())['passed']
    data=torch.load(reference/'reference.pt',weights_only=True,mmap=True)
    root=base/'rvq_ordered_silu_device';root.mkdir(exist_ok=True)
    paths=[Path(__file__),Path('tenstorrent/rvq_ordered_silu.py'),Path('tenstorrent/kernels/rvq/ordered_silu.cpp'),
        Path('tenstorrent/kernels/rvq/ordered_silu.hpp'),Path('tenstorrent/kernels/rvq/LICENSE.sleef.txt')]
    source=root/'source';source.mkdir(exist_ok=True)
    for p in paths:shutil.copyfile(p,source/p.name)
    paths.extend([reference/'reference.pt',reference/'reference_result.json'])
    report={'passed':False,'scope':__doc__,'pid':os.getpid(),'restricted_pci_device':5,'production_codec_changed':False,
        'required':'Bitwise original CPU SiLU on every saved input','cases':[],
        'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths}}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    start=time.monotonic();device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),physical_device_ids=[0])
    try:
        report['opened_device_files']=device_handles();assert report['opened_device_files']==[5]
        for index,case in enumerate(data):
            _,channels,rows=case['input'].shape
            native=ttnn.from_torch(case['input'].transpose(1,2).reshape(1,1,rows,channels).contiguous(),
                dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            output=silu(native);actual=ttnn.to_torch(output).reshape(1,rows,channels).transpose(1,2).contiguous()
            equal=int((actual.view(torch.int32)==case['output'].view(torch.int32)).sum())
            record={'case':case['case'],'name':case['name'],'outputs':actual.numel(),'bitwise_equal_outputs':equal,
                'maximum_absolute_error':float((actual-case['output']).abs().max())}
            report['cases'].append(record);report['stage']=f'{index+1}/{len(data)}';result.write_text(json.dumps(report,indent=2))
            assert equal==actual.numel(),record
            ttnn.deallocate(output);ttnn.deallocate(native)
            if index%39==38:print('SiLU cases passed',index+1,flush=True)
        report['passed']=True;report['stage']='complete';report['output_values']=sum(r['outputs'] for r in report['cases'])
    finally:
        ttnn.close_mesh_device(device);report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
