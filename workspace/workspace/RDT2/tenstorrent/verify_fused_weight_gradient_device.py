"""Bounded native qualification of the experimental single-program weight VJP."""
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
import ttml
from tenstorrent.fused_weight_gradient import weight_gradient
from tenstorrent.split_matmul import matmul
from tenstorrent.verify_fusion_device import device_handles


def error(actual,expected):
    actual=actual.double().flatten();expected=expected.double().flatten()
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    return {'nrmse':float((actual-expected).norm()/expected.norm()),
        'cosine':float((actual@expected)/(actual.norm()*expected.norm()))}


def main():
    torch.set_num_threads(4);torch.manual_seed(536)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/fused_weight_gradient_device');root.mkdir(exist_ok=True)
    paths=[Path(__file__),Path('tenstorrent/fused_weight_gradient.py'),
        Path('tenstorrent/split_matmul.py'),*sorted(Path('tenstorrent/kernels/matrix_weight_gradient').glob('*.cpp'))]
    snapshots=root/'source';snapshots.mkdir(exist_ok=True)
    for path in paths:shutil.copyfile(path,snapshots/path.name)
    reference=root.parent/'split_matmul';assert json.loads((reference/'cpu_result.json').read_text())['passed']
    case=torch.load(reference/'cpu.pt',weights_only=True,mmap=True)[0]
    paths.extend([reference/'cpu.pt',reference/'cpu_result.json',Path('/workspace/state/rdt2/metal-build/ttnn/_ttnncpp.so')])
    fixtures=[(torch.randn(m,k),torch.randn(m,n),'random') for m,n,k in
        [(32,32,32),(33,64,64),(96,96,64),(65,384,384)]]
    fixtures.extend((case['input'][:m],case['dy'][:m],'Qwen KV geometry, original CPU inputs and seeded adjoint') for m in [33,416])
    report={'passed':False,'scope':__doc__,'pid':os.getpid(),'restricted_pci_device':5,
        'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths},
        'thresholds':{'gradient_nrmse':0.001,'gradient_cosine':0.999999},'cases':[]}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();context.open_device([1,1],[0]);start=time.monotonic()
    try:
        report['opened_device_files']=device_handles();assert report['opened_device_files']==[5]
        device=context.get_device()
        for x,dy,scope in fixtures:
            m,k=x.shape;n=dy.shape[-1];expected=dy.T@x
            native_x=ttnn.from_torch(x.reshape(1,1,m,k),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
            native_dy=ttnn.from_torch(dy.reshape(1,1,m,n),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
            report['stage']=f'weight VJP m={m} n={n} k={k}';result.write_text(json.dumps(report,indent=2))
            output=weight_gradient(native_x,native_dy)
            actual=ttnn.to_torch(output).reshape(n,k)
            record={'m':m,'n':n,'k':k,'fixture':scope,**error(actual,expected)}
            report['cases'].append(record);result.write_text(json.dumps(report,indent=2))
            print(json.dumps(record),flush=True)
            assert record['nrmse']<=0.001 and record['cosine']>=0.999999,record
            if n==512:
                record['warm_seconds']={}
                for backend in ['six_matmuls','fused']:
                    samples=[]
                    for repeat in range(4):
                        ttnn.synchronize_device(device);begin=time.monotonic()
                        if backend=='fused':timed=weight_gradient(native_x,native_dy)
                        else:
                            a,b=native_dy,native_x
                            if m%32:
                                padding=[(0,0),(0,0),(0,32-m%32),(0,0)]
                                a=ttnn.pad(a,padding,value=0);b=ttnn.pad(b,padding,value=0)
                            timed=matmul(ttnn.transpose(a,-1,-2),b)
                        ttnn.synchronize_device(device);elapsed=time.monotonic()-begin
                        if repeat:samples.append(elapsed)
                        ttnn.deallocate(timed)
                    record['warm_seconds'][backend]=samples
                record['median_speedup']=sorted(record['warm_seconds']['six_matmuls'])[1]/sorted(record['warm_seconds']['fused'])[1]
                result.write_text(json.dumps(report,indent=2));print(json.dumps(record),flush=True)
            for tensor in [output,native_x,native_dy]:ttnn.deallocate(tensor)
        report['passed']=True;report['stage']='complete'
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
