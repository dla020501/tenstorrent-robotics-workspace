"""PyTorch comparison for native batched FP32 clipping, only PCI 5."""
import hashlib
import json
import math
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES'] = '5'
os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'
os.environ['TT_METAL_WATCHER'] = '1'

import torch
import ttnn
import ttml
from tenstorrent.clip_grad import Fp32ClipGradNorm
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261105)
    root = Path('outputs/tenstorrent/clip_grad_device')
    root.mkdir(exist_ok=True)
    adapters = torch.load('/data/s2/minseok/rdt2-assets/evidence/lora_reference/initial_adapters.pt',weights_only=True,mmap=True)
    actual_shapes = [tuple(t.shape) for t in adapters.values()]
    cases = [('zeros',[(8,128),(129,8),(33,65)],0.0),
             ('below_limit',[(8,128),(129,8),(33,65)],0.001),
             ('clip_and_padding',[(8,3584),(3584,8),(8,3420),(3420,8),(33,65)],0.5),
             ('nan_gradient',[(8,128),(64,8)],1.0),
             ('infinite_gradient',[(8,128),(64,8)],1.0),
             ('all_584_lora_shapes',actual_shapes,0.01)]
    report = {'passed':False,'pid':os.getpid(),'restricted_pci_device':5,'watcher_enabled':True,
              'thresholds':{'norm_rtol':5e-6,'gradient_nrmse':2e-5,'gradient_atol':1e-7,'gradient_rtol':2e-5},
              'native_program_calls':3,'static_cb_bytes_per_core':32768,'cases':[],
              'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                  [Path('tenstorrent/clip_grad.py'),*sorted(Path('tenstorrent/kernels').glob('clip_grad_*.cpp'))]}}
    (root/'result.json').write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context = ttml.autograd.AutoContext.get_instance()
    start = time.monotonic()
    context.open_device([1,1],[0])
    try:
        assert device_handles() == [5]
        device = context.get_device()
        for name,shapes,scale in cases:
            parameters = ttml.NamedParameters()
            references = {}
            for i,shape in enumerate(shapes):
                gradient = torch.randn(1,1,*shape)*scale
                if i == 0 and name in ['nan_gradient','infinite_gradient']:
                    gradient.reshape(-1)[0] = float('nan') if name == 'nan_gradient' else float('inf')
                key = str(i)
                reference = torch.zeros_like(gradient,requires_grad=True)
                reference.grad = gradient.clone()
                references[key] = reference
                parameter = ttml.autograd.Tensor.from_numpy(torch.zeros_like(gradient).numpy(),ttnn.TILE_LAYOUT,ttnn.float32)
                parameter.set_requires_grad(True)
                # Host padding is poisoned before the device logical slice.
                r,c = shape
                padded = torch.full((1,1,32*((r+31)//32),32*((c+31)//32)),float('nan'))
                padded[:,:,:r,:c] = gradient
                raw = ttnn.from_torch(padded,dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
                parameter.set_grad(ttnn.slice(raw,(0,0,0,0),(1,1,r,c)))
                parameters[key] = parameter
            clip = Fp32ClipGradNorm(parameters,1.0)
            expected_norm = torch.nn.utils.clip_grad_norm_([references[key] for key in parameters],1.0)
            observed_norm = float(ttnn.to_torch(clip()).reshape(-1)[0])
            record = {'case':name,'tensors':len(parameters),'norm':observed_norm,'expected_norm':expected_norm.item(),
                      'max_gradient_nrmse':0.0,'coefficient':float(ttnn.to_torch(clip.coefficient).reshape(-1)[0])}
            report['cases'].append(record)
            (root/'result.json').write_text(json.dumps(report,indent=2))
            if name in ['nan_gradient','infinite_gradient']:
                torch.testing.assert_close(torch.tensor(observed_norm),expected_norm,equal_nan=True)
                for key,p in parameters.items():
                    torch.testing.assert_close(ttnn.to_torch(p.get_grad()),references[key].grad,equal_nan=True)
                record['nonfinite_propagation_passed'] = True
                continue
            torch.testing.assert_close(torch.tensor(observed_norm),expected_norm,atol=1e-7,rtol=5e-6)
            for key,p in parameters.items():
                actual = ttnn.to_torch(p.get_grad()).float()
                expected = references[key].grad
                error = ((actual.double()-expected.double()).norm()/expected.double().norm().clamp_min(1e-30)).item()
                record['max_gradient_nrmse'] = max(record['max_gradient_nrmse'],error)
                torch.testing.assert_close(actual,expected,atol=1e-7,rtol=2e-5)
                assert math.isfinite(error) and error <= 2e-5,(key,error)
                if name in ['zeros','below_limit']:
                    assert torch.equal(actual,expected)
            if name == 'clip_and_padding':
                # Reuse the descriptor with entirely different gradient buffers.
                for key,p in parameters.items():
                    value = torch.randn_like(references[key])*0.25
                    references[key].grad = value.clone()
                    p.set_grad(ttnn.from_torch(value,dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device))
                expected_norm = torch.nn.utils.clip_grad_norm_([references[key] for key in parameters],1.0)
                observed_norm = float(ttnn.to_torch(clip()).reshape(-1)[0])
                torch.testing.assert_close(torch.tensor(observed_norm),expected_norm,atol=1e-7,rtol=5e-6)
                for key,p in parameters.items():
                    torch.testing.assert_close(ttnn.to_torch(p.get_grad()),references[key].grad,atol=1e-7,rtol=2e-5)
                record['rebound_buffers_passed'] = True
            (root/'result.json').write_text(json.dumps(report,indent=2))
        report['passed'] = True
    finally:
        context.reset_graph()
        ttml.close_device_mesh()
        report['device_session_seconds'] = time.monotonic()-start
        (root/'result.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
