"""Large BF16-derived FM gradients: FP64 norm oracle and native FP32 clipping.

Records the original CPU FP32 norm separately. The installed Torch FP32
vector norm loses accuracy on large tensors; it cannot be the accuracy oracle.
"""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'

import torch
import ttnn
import ttml
from tenstorrent.clip_grad import Fp32ClipGradNorm
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4);torch.manual_seed(20261105)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/large_clip_grad_device');root.mkdir(exist_ok=True)
    report={'passed':False,'pid':os.getpid(),'restricted_pci_device':5,'scope':__doc__,'cases':[],
        'norm_relative_threshold':5e-6,'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path('tenstorrent/clip_grad.py'),*Path('tenstorrent/kernels').glob('clip_grad_*.cpp')]}}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        device=context.get_device();report['opened_device_files']=device_handles();assert report['opened_device_files']==[5]
        for shape in [(9216,2048),(1024,1024),(4096,1024)]:
            value=torch.randn(1,1,*shape).bfloat16().float()*0.001
            norm64=value.double().norm();norm32=value.norm()
            expected=value*(1.0/(norm64.float()+1e-6)).clamp(max=1.0)
            parameters=ttml.NamedParameters()
            p=ttml.autograd.Tensor.from_numpy(torch.zeros_like(value).numpy(),ttnn.TILE_LAYOUT,ttnn.float32);p.set_requires_grad(True)
            p.set_grad(ttnn.from_torch(value,dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device));parameters['p']=p
            clip=Fp32ClipGradNorm(parameters,1.0);observed=float(ttnn.to_torch(clip()).reshape(-1)[0])
            actual=ttnn.to_torch(p.get_grad()).float()
            error=abs(observed-norm64.item())/norm64.item()
            record={'shape':list(shape),'norm_fp64':norm64.item(),'norm_cpu_fp32':norm32.item(),'norm_native_fp32':observed,
                'native_relative_error_vs_fp64':error,'cpu_fp32_relative_error_vs_fp64':abs(norm32.item()-norm64.item())/norm64.item(),
                'gradient_max_abs':float((actual-expected).abs().max()),'passed':error<=5e-6}
            report['cases'].append(record);result.write_text(json.dumps(report,indent=2))
            torch.testing.assert_close(actual,expected,atol=1e-7,rtol=2e-5)
            assert record['passed'],record
        report['passed']=True
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
