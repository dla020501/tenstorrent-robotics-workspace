"""Native exhaustive finite-BF16 bit decomposition; no learned CPU fallback."""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'

import torch
import ttnn
from tenstorrent.mantissa_split import split
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    base=Path('/data/s2/minseok/rdt2-assets/evidence');reference=base/'mantissa_split_reference'
    assert json.loads((reference/'result.json').read_text())['passed']
    data=torch.load(reference/'evidence.pt',weights_only=True,mmap=True)
    root=base/'mantissa_split_device';root.mkdir(exist_ok=True)
    paths=[Path(__file__),Path('tenstorrent/mantissa_split.py'),Path('tenstorrent/kernels/mantissa_split/worker.cpp'),
           reference/'evidence.pt',reference/'result.json',Path('/workspace/state/rdt2/metal-build/ttnn/_ttnncpp.so')]
    report={'passed':False,'scope':__doc__,'pid':os.getpid(),'restricted_pci_device':5,
            'finite_bf16_patterns':65280,'padding_zeros':256,'production_backend_changed':False,
            'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths}}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    start=time.monotonic();device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),physical_device_ids=[0])
    try:
        assert device_handles()==[5]
        x=ttnn.from_torch(data['input'],dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device)
        original=ttnn.to_torch(x)
        report['input_bitwise_exact']=torch.equal(original.view(torch.int16),data['input'].view(torch.int16))
        assert report['input_bitwise_exact']
        high,low=split(x)
        report['outputs']={}
        for name,value in [('high',high),('low',low)]:
            actual=ttnn.to_torch(value)
            equal=int((actual.view(torch.int16)==data[name].view(torch.int16)).sum())
            report['outputs'][name]={'values':actual.numel(),'bitwise_exact_values':equal}
            result.write_text(json.dumps(report,indent=2))
            assert equal==actual.numel(),report['outputs'][name]
        report['passed']=True;report['stage']='all finite BF16 bit patterns split exactly'
    finally:
        ttnn.close_mesh_device(device);report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='source_sha256'},indent=2),flush=True)


if __name__=='__main__':main()
