"""Full supported decoder projection geometries: fused weight VJP vs six matmuls.

Timing covers synchronized weight-VJP dispatch, with both backends warmed and
three interleaved samples. Model staging, readback and CPU comparisons are
outside the timer. This is not a whole-layer or training-throughput benchmark.
"""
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
from tenstorrent.fused_weight_gradient import weight_gradient
from tenstorrent.split_matmul import matmul
from tenstorrent.verify_fused_weight_gradient_device import error
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4);torch.manual_seed(416448)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/fused_weight_gradient_decoder_shapes');root.mkdir(exist_ok=True)
    paths=[Path(__file__),Path('tenstorrent/fused_weight_gradient.py'),Path('tenstorrent/split_matmul.py'),
        Path('tenstorrent/verify_fused_weight_gradient_device.py'),
        *sorted(Path('tenstorrent/kernels/matrix_weight_gradient').glob('*.cpp'))]
    source=root/'source';source.mkdir(exist_ok=True)
    for p in paths:shutil.copyfile(p,source/p.name)
    paths.append(Path('/workspace/state/rdt2/metal-build/ttnn/_ttnncpp.so'))
    report={'passed':False,'scope':__doc__,'pid':os.getpid(),'restricted_pci_device':5,
        'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths},
        'thresholds':{'gradient_nrmse':0.001,'gradient_cosine':0.999999},'cases':[]}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    start=time.monotonic();device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),physical_device_ids=[0])
    try:
        report['opened_device_files']=device_handles();assert report['opened_device_files']==[5]
        for m in [416,448]:
            for n,k in [(512,3584),(3584,3584),(18944,3584),(3584,18944)]:
                x=torch.randn(m,k);dy=torch.randn(m,n)/64;expected=dy.T@x
                native_x=ttnn.from_torch(x.reshape(1,1,m,k),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
                native_dy=ttnn.from_torch(dy.reshape(1,1,m,n),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
                record={'m':m,'n':n,'k':k,'errors':{},'warm_seconds':{'six_matmuls':[],'fused':[]}}
                report['cases'].append(record);report['stage']=f'm={m} n={n} k={k}';result.write_text(json.dumps(report,indent=2))
                for repeat in range(4):
                    modes=['six_matmuls','fused'] if repeat%2==0 else ['fused','six_matmuls']
                    for mode in modes:
                        ttnn.synchronize_device(device);begin=time.monotonic()
                        output=weight_gradient(native_x,native_dy) if mode=='fused' else matmul(ttnn.transpose(native_dy,-1,-2),native_x)
                        ttnn.synchronize_device(device);elapsed=time.monotonic()-begin
                        if repeat:record['warm_seconds'][mode].append(elapsed)
                        else:
                            record['errors'][mode]=error(ttnn.to_torch(output).reshape(n,k),expected)
                            metric=record['errors'][mode]
                            assert metric['nrmse']<=0.001 and metric['cosine']>=0.999999,record
                        ttnn.deallocate(output)
                record['median_speedup']=sorted(record['warm_seconds']['six_matmuls'])[1]/sorted(record['warm_seconds']['fused'])[1]
                result.write_text(json.dumps(report,indent=2));print(json.dumps(record),flush=True)
                for tensor in [native_x,native_dy]:ttnn.deallocate(tensor)
        report['passed']=True;report['stage']='complete'
    finally:
        ttnn.close_mesh_device(device);report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
