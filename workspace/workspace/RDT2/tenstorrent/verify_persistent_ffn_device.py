"""Qualify complete resident FM FFN forward and all four input/weight VJPs."""
import hashlib
import json
import math
import os
import statistics
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'
os.environ['TT_METAL_WATCHER']='1'

import torch
import ttnn
import ttml
from tenstorrent.persistent_ffn import PersistentFFN
from tenstorrent.sfpu_swiglu import FusedSwiGLU
from tenstorrent.ttml_linear import DirectLinear
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261104)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/runtime_ffn_device')
    root.mkdir(exist_ok=True)
    report={'passed':False,'pid':os.getpid(),'restricted_pci_device':5,'scope':__doc__,
            'watcher_enabled':True,'cases':[],
            'thresholds':{'native_bitwise_exact':True,'cpu_nrmse':0.01,'cpu_cosine':0.9999},
            'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                [Path('tenstorrent/persistent_ffn.py'),Path('tenstorrent/resident_program.py'),
                 *sorted(Path('tenstorrent/kernels').glob('resident_program*'))]}}
    result=root/'result.json'
    result.write_text(json.dumps(report,indent=2))
    cases=[]
    for width,hidden,kind in [(64,96,'random'),(64,96,'zero'),(288,544,'chunk_tail'),(1024,2816,'production')]:
        shapes=[(1,1,32,width),(1,1,hidden,width),(1,1,hidden,width),(1,1,width,hidden)]
        cpu=[(torch.randn(shape)/math.sqrt(shape[-1] if i else 1)).bfloat16().requires_grad_()
             for i,shape in enumerate(shapes)]
        if kind=='zero':
            cpu[0].data.zero_()
        x,w1,w3,w2=cpu
        seed=torch.randn(1,1,32,width).bfloat16()
        seed[:,:,28:]=0
        output=torch.nn.functional.linear(torch.nn.functional.silu(torch.nn.functional.linear(x,w1[0,0]))*
                                           torch.nn.functional.linear(x,w3[0,0]),w2[0,0])
        output.backward(seed)
        cases.append((width,hidden,kind,cpu,seed,[output.detach(),*[p.grad for p in cpu]]))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance()
    start=time.monotonic()
    context.open_device([1,1],[0])
    try:
        report['opened_device_files']=device_handles()
        assert report['opened_device_files']==[5]
        programs,swiglu_programs={},{}
        for width,hidden,kind,cpu,seed,expected in cases:
            observed={}
            samples={path+'_'+phase:[] for path in ['separate','resident'] for phase in ['forward','backward']}
            repeats=6 if kind=='production' else 1
            for iteration in range(repeats):
                for path in ['separate','resident']:
                    inputs=[ttml.autograd.Tensor.from_numpy(p.detach().float().numpy(),ttnn.TILE_LAYOUT,ttnn.bfloat16) for p in cpu]
                    for p in inputs:
                        p.set_requires_grad(True)
                    native_seed=ttnn.from_torch(seed,dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=context.get_device())
                    report['stage']=f'{kind} {iteration} {path} forward'
                    result.write_text(json.dumps(report,indent=2))
                    ttnn.synchronize_device(context.get_device())
                    before=time.perf_counter()
                    if path=='separate':
                        gate=DirectLinear.apply(inputs[0],inputs[1],None,{})
                        up=DirectLinear.apply(inputs[0],inputs[2],None,{})
                        activation=FusedSwiGLU.apply(gate,up,swiglu_programs)
                        actual=DirectLinear.apply(activation,inputs[3],None,{})
                    else:
                        actual=PersistentFFN.apply(*inputs,programs)
                    ttnn.synchronize_device(context.get_device())
                    samples[path+'_forward'].append(1000*(time.perf_counter()-before))
                    report['stage']=f'{kind} {iteration} {path} backward'
                    result.write_text(json.dumps(report,indent=2))
                    actual.set_grad(native_seed)
                    before=time.perf_counter()
                    actual.backward(False)
                    ttnn.synchronize_device(context.get_device())
                    samples[path+'_backward'].append(1000*(time.perf_counter()-before))
                    if not iteration:
                        observed[path]=[torch.from_numpy(actual.to_numpy(ttnn.float32)),
                                        *[ttnn.to_torch(p.get_grad()).float() for p in inputs]]
                    context.reset_graph()
            record={'width':width,'hidden':hidden,'kind':kind,
                    'native_bitwise_exact':[torch.equal(a.contiguous().view(torch.int32),b.contiguous().view(torch.int32))
                        for a,b in zip(observed['resident'],observed['separate'])], 'cpu_errors':[]}
            for actual,reference in zip(observed['resident'],expected):
                a,b=actual.double().flatten(),reference.double().flatten()
                nrmse=((a-b).norm()/b.norm().clamp_min(1e-30)).item()
                cosine=((a*b).sum()/(a.norm()*b.norm()).clamp_min(1e-30)).item() if bool(b.any()) else 1.0
                record['cpu_errors'].append({'nrmse':nrmse,'cosine':cosine})
            if repeats>1:
                record['warm_samples_ms']={name:values[1:] for name,values in samples.items()}
                record['warm_median_ms']={name:statistics.median(values[1:]) for name,values in samples.items()}
            report['cases'].append(record)
            torch.save({'native':observed,'cpu':expected},root/f'evidence_{kind}.pt')
            result.write_text(json.dumps(report,indent=2))
            assert all(record['native_bitwise_exact']),record
            assert all(e['nrmse']<=0.01 and e['cosine']>=0.9999 for e in record['cpu_errors']),record
        report['static_arithmetic_programs']={'forward':{'resident':1,'separate':4},
                                             'backward':{'resident':1,'separate':8}}
        report['separate_backward_transpose_operations']=9
        report['static_cb_bytes_per_core']=182528
        report['passed']=True
        report['stage']='complete'
    finally:
        context.reset_graph()
        ttml.close_device_mesh()
        report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
