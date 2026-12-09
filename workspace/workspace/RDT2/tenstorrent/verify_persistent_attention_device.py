"""Resident GQA forward/VJP against the existing native path and CPU Math."""
import hashlib
import json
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
from torch.nn.attention import SDPBackend,sdpa_kernel
from tenstorrent.native_program import NativeProgram
from tenstorrent.persistent_attention import PersistentAttention
from tenstorrent.ttml_attention import PreciseAttention
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261104)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/runtime_attention_device')
    root.mkdir(exist_ok=True)
    report={'passed':False,'pid':os.getpid(),'restricted_pci_device':5,'scope':__doc__,
            'watcher_enabled':True,'cases':[],
            'thresholds':{'native_bitwise_exact':True,'cpu_nrmse':0.003,'cpu_atol':1e-3,'cpu_rtol':1/128},
            'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                [Path('tenstorrent/persistent_attention.py'),Path('tenstorrent/resident_program.py'),
                 *sorted(Path('tenstorrent/kernels').glob('resident_program*'))]}}
    result=root/'result.json'
    result.write_text(json.dumps(report,indent=2))
    old={name:{length:NativeProgram(Path('outputs/tenstorrent/fusion_compile')/
         (f'fp32_softmax_{name}.json' if length==32 else f'fp32_softmax_{name}_256_{length}.json'))
         for length in [32,416]} for name in ['forward','backward']}
    old['row_dot']={}
    cases=[]
    for length,valid,frozen,kind in [(32,28,False,'self'),(32,0,False,'all_masked'),
                                   (416,404,True,'cross_frozen'),(416,404,False,'cross_trainable')]:
        cpu=[torch.randn(1,heads,rows,128).bfloat16().requires_grad_(not frozen or i==0)
             for i,(heads,rows) in enumerate([(8,32),(4,length),(4,length)])]
        mask=(torch.arange(length)<valid).reshape(1,1,1,length).expand(1,1,32,length).clone()
        if kind=='cross_trainable':
            mask[:,:,0]=False
            mask[:,:,1,20:]=False
        q,k,v=cpu
        with sdpa_kernel(SDPBackend.MATH):
            expected=torch.nn.functional.scaled_dot_product_attention(q,k.repeat_interleave(2,1),v.repeat_interleave(2,1),attn_mask=mask)
        seed=torch.randn_like(expected)
        expected.backward(seed)
        cases.append((kind,cpu,mask,seed,[expected.detach(),*[p.grad for p in cpu if p.requires_grad]]))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance()
    start=time.monotonic()
    context.open_device([1,1],[0])
    try:
        report['opened_device_files']=device_handles()
        assert report['opened_device_files']==[5]
        programs={}
        for kind,cpu,mask,seed,expected in cases:
            observed={}
            times={path+'_'+phase:[] for path in ['separate','resident'] for phase in ['forward','backward']}
            repeats=6 if kind in ('self','cross_frozen') else 1
            for iteration in range(repeats):
                for path in ['separate','resident']:
                    inputs=[ttml.autograd.Tensor.from_numpy(p.detach().float().numpy(),ttnn.TILE_LAYOUT,ttnn.bfloat16) for p in cpu]
                    for x,p in zip(inputs,cpu):
                        x.set_requires_grad(p.requires_grad)
                    m=ttml.autograd.Tensor.from_numpy(mask.float().contiguous().numpy(),ttnn.TILE_LAYOUT,ttnn.bfloat16)
                    native_seed=ttnn.from_torch(seed,dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=context.get_device())
                    report['stage']=f'{kind} {iteration} {path} forward'
                    result.write_text(json.dumps(report,indent=2))
                    ttnn.synchronize_device(context.get_device())
                    before=time.perf_counter()
                    if path=='separate':
                        actual=PreciseAttention.apply(*inputs,m,old)
                    else:
                        actual=PersistentAttention.apply(*inputs,m,programs)
                    ttnn.synchronize_device(context.get_device())
                    times[path+'_forward'].append(1000*(time.perf_counter()-before))
                    actual.set_grad(native_seed)
                    report['stage']=f'{kind} {iteration} {path} backward'
                    result.write_text(json.dumps(report,indent=2))
                    before=time.perf_counter()
                    actual.backward(False)
                    ttnn.synchronize_device(context.get_device())
                    times[path+'_backward'].append(1000*(time.perf_counter()-before))
                    assert all(not p.is_grad_initialized() for p in inputs if not p.get_requires_grad())
                    if not iteration:
                        observed[path]=[torch.from_numpy(actual.to_numpy(ttnn.float32)),
                            *[ttnn.to_torch(p.get_grad()).float() for p in inputs if p.get_requires_grad()]]
                    context.reset_graph()
            record={'kind':kind,'native_bitwise_exact':[torch.equal(a.contiguous().view(torch.int32),b.contiguous().view(torch.int32))
                    for a,b in zip(observed['resident'],observed['separate'])], 'cpu_errors':[], 'cpu_elementwise_passed':[]}
            for actual,reference in zip(observed['resident'],expected):
                a,b=actual.double(),reference.double()
                record['cpu_errors'].append(((a-b).norm()/b.norm().clamp_min(1e-12)).item())
                record['cpu_elementwise_passed'].append(bool(torch.all((a-b).abs()<=1e-3+b.abs()/128)))
            if repeats>1:
                record['warm_samples_ms']={name:values[1:] for name,values in times.items()}
                record['warm_median_ms']={name:statistics.median(values[1:]) for name,values in times.items()}
            report['cases'].append(record)
            torch.save({'native':observed,'cpu':expected,'inputs':[p.detach() for p in cpu],'mask':mask,'seed':seed},root/f'evidence_{kind}.pt')
            result.write_text(json.dumps(report,indent=2))
            assert all(record['native_bitwise_exact']),record
            assert all(record['cpu_elementwise_passed']) and max(record['cpu_errors'])<=0.003,record
        report['resident_dispatches']={'forward':1,'backward':1}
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
