"""Bounded wide RMS forward/VJP checks with Watcher, on PCI 5 only."""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES'] = '5'
os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'
os.environ['TT_METAL_WATCHER'] = '1'

import torch
import ttnn
import ttml
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLRMSNorm
from tenstorrent.sfpu_rms import StreamingRMS
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261104)
    cases = []
    for rows,width,epsilon,amplitude in [(32,128,1e-6,1),(32,1024,1e-5,1),(416,3584,1e-6,1),
                                        (416,3584,1e-6,0),(32,3584,1e-6,1e-5),(4096,128,1e-6,1)]:
        x = (torch.randn(rows,width)*amplitude).bfloat16().requires_grad_()
        seed = torch.randn_like(x)
        # Use the original module: two separate x.float() expressions would
        # create two BF16 cast adjoints and an extra BF16 gradient addition.
        norm = Qwen2_5_VLRMSNorm(width,eps=epsilon).bfloat16()
        expected = norm(x)
        inverse = (x.detach().float().square().mean(-1,keepdim=True)+epsilon).rsqrt()
        gradient, = torch.autograd.grad(expected,x,seed)
        cases.append((x.detach(),seed,epsilon,expected.detach(),gradient,inverse.detach()))
    root = Path('outputs/tenstorrent/streaming_rms_device')
    root.mkdir(exist_ok=True)
    report = {'passed':False,'pid':os.getpid(),'restricted_pci_device':5,'watcher_enabled':True,
              'reference':'Original Qwen2_5_VLRMSNorm with unit gain, one shared FP32 input cast',
              'static_cb_bytes_per_core':24576,
              'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                [Path('tenstorrent/sfpu_rms.py'),*sorted(Path('tenstorrent/kernels').glob('sfpu_rms_*.cpp'))]},
              'thresholds':{'nrmse':0.001,'atol':1e-7,'rtol':1/128},'cases':[]}
    assert not device_handles(),device_handles()
    context = ttml.autograd.AutoContext.get_instance()
    start = time.monotonic()
    context.open_device([1,1],[0])
    try:
        report['opened_device_files'] = device_handles()
        assert report['opened_device_files'] == [5]
        for x,seed,epsilon,expected,gradient,inverse in cases:
            report['executing_shape'] = list(x.shape)
            (root/'result.json').write_text(json.dumps(report,indent=2))
            leaf = ttml.autograd.Tensor.from_numpy(x.float().reshape(1,1,*x.shape).numpy(),ttnn.TILE_LAYOUT,ttnn.bfloat16)
            leaf.set_requires_grad(True)
            output = StreamingRMS.apply(leaf,epsilon)
            observed = torch.from_numpy(output.to_numpy(ttnn.float32)).reshape_as(x)
            output.set_grad(ttnn.from_torch(seed.reshape(1,1,*x.shape),dtype=ttnn.bfloat16,
                            layout=ttnn.TILE_LAYOUT,device=context.get_device()))
            output.backward(False)
            dx = ttnn.to_torch(leaf.get_grad()).reshape_as(x).float()
            errors = {name:((a-b.float()).norm()/b.float().norm().clamp_min(1e-12)).item()
                       for name,a,b in [('forward',observed,expected),('backward',dx,gradient)]}
            record = {'shape':list(x.shape),'epsilon':epsilon,'zero_input':bool(x.count_nonzero()==0),'errors':errors}
            report['cases'].append(record)
            torch.save({'x':x,'seed':seed,'actual':observed,'expected':expected,
                        'actual_gradient':dx,'expected_gradient':gradient},root/f'case_{len(report["cases"])}.pt')
            (root/'result.json').write_text(json.dumps(report,indent=2))
            for a,b in [(observed,expected),(dx,gradient)]:
                torch.testing.assert_close(a,b.float(),atol=1e-7,rtol=1/128)
            assert max(errors.values()) <= 0.001,record
            context.reset_graph()
        report['passed'] = True
    finally:
        context.reset_graph()
        ttml.close_device_mesh()
        report['device_session_seconds'] = time.monotonic()-start
        (root/'result.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
