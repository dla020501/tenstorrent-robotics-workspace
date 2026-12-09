"""Qualify BF16 fused residual/gate and measure warm native launch reduction."""
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES'] = '5'
os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'
os.environ['TT_METAL_WATCHER'] = '1'

import torch
import ttnn
import ttml
from tenstorrent.native_program import NativeProgram
from tenstorrent.sfpu_gated_residual import gated_residual,FusedGatedResidual
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261104)
    root = Path('outputs/tenstorrent/gated_residual_device')
    root.mkdir(exist_ok=True)
    report = {'passed':False,'pid':os.getpid(),'restricted_pci_device':5,'watcher_enabled':True,
              'static_cb_bytes_per_core':12288,'cases':[],
              'source_sha256':{str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
                  [Path('tenstorrent/sfpu_gated_residual.py'),*sorted(Path('tenstorrent/kernels').glob('sfpu_gated_residual_*.cpp'))]},
              'thresholds':{'forward_and_branch_grad_exact':True,'gate_gradient_nrmse':0.001,'gate_gradient_atol':1e-7,'gate_gradient_rtol':1/128}}
    (root/'result.json').write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context = ttml.autograd.AutoContext.get_instance()
    start = time.monotonic()
    context.open_device([1,1],[0])
    try:
        assert device_handles() == [5]
        device = context.get_device()
        programs = {}
        for width,zero_gate in [(128,False),(1024,False),(1024,True),(8192,False)]:
            x,branch = [torch.randn(1,1,32,width).bfloat16().requires_grad_() for _ in range(2)]
            gate = (torch.zeros(1,1,1,width) if zero_gate else torch.randn(1,1,1,width)).bfloat16().requires_grad_()
            seed = torch.randn_like(x)
            seed[:,:,28:] = 0
            expected = x+branch*gate
            expected.backward(seed)
            values = [ttml.autograd.Tensor.from_numpy(t.detach().float().numpy(),ttnn.TILE_LAYOUT,ttnn.bfloat16) for t in [x,branch,gate]]
            for t in values:
                t.set_requires_grad(True)
            actual = FusedGatedResidual.apply(*values,programs)
            output = torch.from_numpy(actual.to_numpy(ttnn.float32))
            actual.set_grad(ttnn.from_torch(seed,dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device))
            actual.backward(False)
            gradients = [ttnn.to_torch(t.get_grad()).float() for t in values]
            error = ((gradients[2]-gate.grad.float()).norm()/gate.grad.float().norm().clamp_min(1e-30)).item()
            record = {'width':width,'zero_gate':zero_gate,'forward_exact':torch.equal(output,expected.float()),
                      'identity_gradient_exact':torch.equal(gradients[0],seed.float()),
                      'branch_gradient_exact':torch.equal(gradients[1],branch.grad.float()),'gate_gradient_nrmse':error}
            report['cases'].append(record)
            torch.save({'actual':output,'expected':expected.detach(),'actual_gradients':gradients,
                        'expected_gradients':[x.grad,branch.grad,gate.grad]},root/f'evidence_{width}_{zero_gate}.pt')
            (root/'result.json').write_text(json.dumps(report,indent=2))
            assert record['forward_exact'] and record['identity_gradient_exact'] and record['branch_gradient_exact'],record
            torch.testing.assert_close(gradients[2],gate.grad.float(),atol=1e-7,rtol=1/128)
            assert error <= 0.001,record
            context.reset_graph()
        width = 1024
        x,branch,gate,dy = [ttnn.from_torch(torch.randn(shape).bfloat16(),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device)
                            for shape in [(1,1,32,width),(1,1,32,width),(1,1,1,width),(1,1,32,width)]]
        sum_program = NativeProgram('outputs/tenstorrent/fusion_compile/bf16_column_sum_32_1024.json')
        samples = {name:[] for name in ['fused_forward','separate_forward','fused_backward','separate_backward']}
        # First iteration warms every path; timings include explicit completion
        # synchronization and do not establish full-model latency.
        for iteration in range(8):
            for name in samples:
                ttnn.synchronize_device(device)
                before = time.perf_counter()
                if name == 'fused_forward':
                    result = gated_residual(x,branch,gate,programs)
                elif name == 'separate_forward':
                    result = ttnn.add(x,ttnn.multiply(branch,gate,fast_and_approximate_mode=False),fast_and_approximate_mode=False)
                elif name == 'fused_backward':
                    result = gated_residual(dy,branch,gate,programs,True)
                else:
                    grad_branch = ttnn.multiply(dy,gate,fast_and_approximate_mode=False)
                    product = ttnn.multiply(dy,branch,fast_and_approximate_mode=False)
                    grad_gate = ttnn.empty((32,width),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device)
                    sum_program(ttnn.reshape(product,(32,width)),grad_gate)
                    result = grad_branch,grad_gate
                ttnn.synchronize_device(device)
                elapsed = 1000*(time.perf_counter()-before)
                if iteration:
                    samples[name].append(elapsed)
        report['warm_samples_ms'] = samples
        report['warm_median_ms'] = {name:statistics.median(values) for name,values in samples.items()}
        report['program_dispatches'] = {'forward':{'fused':1,'separate':2},'backward':{'fused':1,'separate':3}}
        report['timing_scope'] = 'Single 32x1024 residual/gate segment, synchronization included, Watcher enabled; not model speedup'
        report['passed'] = True
    finally:
        context.reset_graph()
        ttml.close_device_mesh()
        report['device_session_seconds'] = time.monotonic()-start
        (root/'result.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
