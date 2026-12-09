"""Qualify runtime commands, many buffers, and immutable queued schedules."""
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
from tenstorrent.sfpu_linear import linear
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261104)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/resident_program_device')
    root.mkdir(exist_ok=True)
    report={'passed':False,'pid':os.getpid(),'restricted_pci_device':5,'watcher_enabled':True,'cases':[],
            'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                [Path('tenstorrent/resident_program.py'),*sorted(Path('tenstorrent/kernels').glob('resident_program*'))]}}
    result=root/'result.json'
    result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance()
    before=time.monotonic()
    context.open_device([1,1],[0])
    try:
        device=context.get_device()
        report['opened_device_files']=device_handles()
        assert report['opened_device_files']==[5]
        programs={}
        x,w=[ttnn.from_torch(torch.randn(shape).bfloat16(),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device)
             for shape in [(1,1,32,64),(1,1,96,64)]]
        expected=linear(x,w)
        actual=ttnn.empty((1,1,32,96),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device)
        report['stage']='single runtime matrix command'
        result.write_text(json.dumps(report,indent=2))
        dispatch_program([x,w,actual],[[0,0,1,2,32,96,64,0,0,1,1,1,2]],programs)
        same=torch.equal(ttnn.to_torch(actual).view(torch.int16),ttnn.to_torch(expected).view(torch.int16))
        report['cases'].append({'kind':'matrix','bitwise_exact':same})
        result.write_text(json.dumps(report,indent=2))
        assert same
        for count in [2,513]:
            values=[torch.randn(1,1,32,32).bfloat16() for _ in range(count+1)]
            expected=values[0]
            targets=[]
            for value in values[1:]:
                expected=expected+value
                targets.append(expected)
            native=[ttnn.from_torch(t,dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device) for t in values]
            outputs=[ttnn.empty_like(native[0]) for _ in range(count)]
            tensors=native+outputs
            phases=[[6,0 if i==0 else len(native)+i-1,i+1,len(native)+i,32,32,0,0,0,1,1,1,1] for i in range(count)]
            report['stage']=f'{count}-command runtime chain'
            result.write_text(json.dumps(report,indent=2))
            dispatch_program(tensors,phases,programs)
            exact=[torch.equal(ttnn.to_torch(t).view(torch.int16),ref.view(torch.int16)) for t,ref in zip(outputs,targets)]
            report['cases'].append({'kind':'addition_chain','phases':count,'tensors':len(tensors),'all_intermediates_bitwise_exact':all(exact)})
            result.write_text(json.dumps(report,indent=2))
            assert all(exact)
        queued=[]
        for i in range(4):
            values=[torch.full((1,1,32,32),i+0.5).bfloat16(),torch.full((1,1,32,32),-0.25*i).bfloat16()]
            native=[ttnn.from_torch(t,dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device) for t in values]
            output=ttnn.empty_like(native[0])
            dispatch_program([*native,output],[[6,0,1,2,32,32,0,0,0,1,1,1,1]],programs)
            queued.append((output,values[0]+values[1]))
        assert all(torch.equal(ttnn.to_torch(a).view(torch.int16),b.view(torch.int16)) for a,b in queued)
        report['queued_immutable_tables_exact']=True
        report['runtime_argument_bound']={'reader_common':2,'compute_common':1,'writer_common':2}
        report['passed']=True
        report['stage']='complete'
    finally:
        context.reset_graph()
        ttml.close_device_mesh()
        report['device_session_seconds']=time.monotonic()-before
        result.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
