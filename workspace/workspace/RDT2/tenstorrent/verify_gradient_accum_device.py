"""FP32 batch means for mixed gradients and all 250 actual FM shapes on PCI 5."""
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
from tenstorrent.checkpoint_layout import to_ttml_layout
from tenstorrent.gradient_accum import Fp32GradientAccumulator
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4);torch.manual_seed(20261105)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/gradient_accum_device');root.mkdir(exist_ok=True)
    source=Path('outputs/tenstorrent/checkpoint')
    weights=torch.load((source/'weights_path.txt').read_text(),weights_only=True,mmap=True,map_location='cpu')
    trainable=json.loads(Path('/data/s2/minseok/rdt2-assets/evidence/fm_resident_expert_training/result.json').read_text())['trainable_names']
    full=[tuple(to_ttml_layout(name,weights[name],4,128).shape)[-2:] for name in trainable]
    report={'passed':False,'pid':os.getpid(),'restricted_pci_device':5,'scope':__doc__,'cases':[],
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path('tenstorrent/gradient_accum.py'),*Path('tenstorrent/kernels').glob('gradient_accum_*.cpp')]}}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        device=context.get_device();report['opened_device_files']=device_handles();assert report['opened_device_files']==[5]
        for case,shapes,mixed,counts in [('mixed_partial',[(1,20),(24,20),(8,128),(129,8),(33,65)],True,[3,2]),
                                        ('all_250_fm_shapes',full,False,[3])]:
            parameters=ttml.NamedParameters()
            for i,shape in enumerate(shapes):
                p=ttml.autograd.Tensor.from_numpy(torch.zeros(1,1,*shape).numpy(),ttnn.TILE_LAYOUT,ttnn.bfloat16)
                p.set_requires_grad(True);parameters[str(i)]=p
            accumulator=Fp32GradientAccumulator(parameters)
            for count in counts:
                accumulator.reset();expected={}
                for micro in range(count):
                    for key,p in parameters.items():
                        i=int(key)
                        dtype=ttnn.float32 if mixed and i%2 else ttnn.bfloat16
                        value=torch.randn(1,1,*shapes[i])/128
                        if dtype==ttnn.bfloat16:value=value.bfloat16().float()
                        key=str(i)
                        expected[key]=value.clone() if micro==0 else expected[key]+value
                        # Poison physical padding to verify logical extraction.
                        rows,cols=shapes[i]
                        padded=torch.full((1,1,32*((rows+31)//32),32*((cols+31)//32)),float('nan'))
                        padded[:,:,:rows,:cols]=value
                        raw=ttnn.from_torch(padded,dtype=dtype,layout=ttnn.TILE_LAYOUT,device=device)
                        p.set_grad(ttnn.slice(raw,(0,0,0,0),(1,1,rows,cols)))
                    accumulator.add()
                accumulator.finish()
                different=[]
                for key,p in parameters.items():
                    actual=ttnn.to_torch(p.get_grad()).float()
                    target=expected[key]*(1.0/count)
                    if not torch.equal(actual.view(torch.int32),target.view(torch.int32)):different.append(key)
                    assert p.get_grad().dtype==ttnn.float32
                record={'case':case,'parameters':len(parameters),'microbatches':count,'different_tensors':different,'bitwise_exact':not different,
                    'native_programs':count+1,'static_cb_bytes_per_core':29184}
                report['cases'].append(record);result.write_text(json.dumps(report,indent=2))
                assert not different,record
        report['passed']=True
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
