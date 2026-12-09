"""Native rectangle masks and register-token row insertion/extraction on PCI 5."""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'
os.environ['TT_METAL_WATCHER']='1'

import torch
import ttnn
import ttml
from tenstorrent.resident_program import dispatch_program
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4);torch.manual_seed(20261108)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/resident_expert_boundaries_device');root.mkdir(exist_ok=True)
    report={'passed':False,'pid':os.getpid(),'restricted_pci_device':5,'scope':__doc__,'cases':[],
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path('tenstorrent/resident_program.py'),*sorted(Path('tenstorrent/kernels').glob('resident_program*'))]}}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        device=context.get_device();report['opened_device_files']=device_handles();assert report['opened_device_files']==[5]
        programs={}
        for rows,width,valid_rows,valid_width in [(32,32,24,20),(1024,32,1024,20),(32,4096,20,4096)]:
            cpu=torch.randn(1,1,rows,width).bfloat16()
            cpu[...,valid_rows:,:]=torch.nan;cpu[...,:,valid_width:]=torch.nan
            expected=torch.zeros_like(cpu);expected[...,:valid_rows,:valid_width]=cpu[...,:valid_rows,:valid_width]
            a=ttnn.from_torch(cpu,dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device);out=ttnn.empty_like(a)
            dispatch_program([a,out],[[13,0,0,1,rows,width,valid_width,valid_rows,0,1,1,1,2]],programs)
            exact=torch.equal(ttnn.to_torch(out).view(torch.int16),expected.view(torch.int16))
            report['cases'].append({'rectangle':[rows,width,valid_rows,valid_width],'bitwise_exact':exact})
            result.write_text(json.dumps(report,indent=2));assert exact
        source=torch.randn(1,1,32,1024).bfloat16();source[...,4:,:]=torch.nan
        guard=torch.full((1,1,32,1024),0.375).bfloat16();expected=guard.clone();expected[...,24:28,:]=source[...,:4,:]
        a,b=[ttnn.from_torch(p,dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device) for p in [source,guard]]
        dispatch_program([a,b],[[13,0,0,1,32,1024,0,4,24,1,1,1,2]],programs)
        exact=torch.equal(ttnn.to_torch(b).view(torch.int16),expected.view(torch.int16))
        report['row_insertion_preserves_guard_rows']=exact;assert exact
        out=ttnn.empty_like(b)
        dispatch_program([b,out],[[13,0,0,1,32,1024,0,4,0,1,25,1,2]],programs)
        expected=torch.zeros_like(guard);expected[...,:4,:]=source[...,:4,:]
        exact=torch.equal(ttnn.to_torch(out).view(torch.int16),expected.view(torch.int16))
        report['register_gradient_extraction_and_padding_exact']=exact;assert exact
        report['passed']=True;report['stage']='complete'
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
