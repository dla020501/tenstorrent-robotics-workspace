"""Compare fused SwiGLU with the existing native path and CPU BF16 VJP."""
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
from tenstorrent.sfpu_swiglu import FusedSwiGLU
from tenstorrent.ttml_ops import PreciseSiLU
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261104)
    root = Path('outputs/tenstorrent/swiglu_device')
    root.mkdir(exist_ok=True)
    report = {'passed':False,'pid':os.getpid(),'restricted_pci_device':5,'watcher_enabled':True,
              'scope':__doc__,'static_cb_bytes_per_core':14336,'cases':[],
              'thresholds':{'native_forward_and_vjp_exact':True,'cpu_nrmse':0.01,'cpu_pcc':0.9999},
              'source_sha256':{str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
                  [Path('tenstorrent/sfpu_swiglu.py'),*sorted(Path('tenstorrent/kernels').glob('sfpu_swiglu_*.cpp'))]}}
    (root/'result.json').write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context = ttml.autograd.AutoContext.get_instance()
    start = time.monotonic()
    context.open_device([1,1],[0])
    try:
        assert device_handles() == [5]
        report['opened_device_files'] = device_handles()
        programs = {}
        for rows,width,kind in [(32,2816,'random'),(32,2816,'extremes'),
                                (1536,3420,'random'),(416,18944,'random'),(448,18944,'random')]:
            shape = (1,1,rows,width)
            gate,up = [torch.randn(shape).bfloat16().requires_grad_() for _ in range(2)]
            if kind == 'extremes':
                gate.data.copy_(torch.linspace(-80,80,width).bfloat16().expand_as(gate))
                gate.data[...,0] = 0
                up.data[...,1] = 0
            seed = torch.randn_like(gate)
            cpu = torch.nn.functional.silu(gate)*up
            cpu.backward(seed)
            packed_width = 32*((width+31)//32)
            old_programs = {(rows,packed_width):tuple(NativeProgram(
                f'outputs/tenstorrent/fusion_compile/{name}_{rows}_{packed_width}.json')
                for name in ['bf16_silu_forward','bf16_silu_backward'])}
            observed = {}
            times = {name:[] for name in ['separate_forward','separate_backward','fused_forward','fused_backward']}
            repetitions = 6 if (rows,width,kind) == (32,2816,'random') else 1
            for iteration in range(repetitions):
                for path in ['separate','fused']:
                    inputs = [ttml.autograd.Tensor.from_numpy(x.detach().float().numpy(),ttnn.TILE_LAYOUT,ttnn.bfloat16)
                              for x in [gate,up]]
                    for value in inputs:
                        value.set_requires_grad(True)
                    native_seed = ttnn.from_torch(seed,dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=context.get_device())
                    ttnn.synchronize_device(context.get_device())
                    before = time.perf_counter()
                    if path == 'separate':
                        output = PreciseSiLU.apply(inputs[0],old_programs)*inputs[1]
                    else:
                        output = FusedSwiGLU.apply(*inputs,programs)
                    ttnn.synchronize_device(context.get_device())
                    times[path+'_forward'].append(1000*(time.perf_counter()-before))
                    output.set_grad(native_seed)
                    before = time.perf_counter()
                    output.backward(False)
                    ttnn.synchronize_device(context.get_device())
                    times[path+'_backward'].append(1000*(time.perf_counter()-before))
                    if not iteration:
                        observed[path] = [torch.from_numpy(output.to_numpy(ttnn.float32)),
                                          *[ttnn.to_torch(x.get_grad()).float() for x in inputs]]
                    context.reset_graph()
            record = {'rows':rows,'width':width,'kind':kind,
                      'native_exact':[torch.equal(a.contiguous().view(torch.int32),b.contiguous().view(torch.int32))
                                      for a,b in zip(observed['fused'],observed['separate'])],
                      'cpu_errors':[]}
            for actual,expected in zip(observed['fused'],[cpu.detach(),gate.grad,up.grad]):
                a,b = actual.double().flatten(),expected.double().flatten()
                nrmse = ((a-b).norm()/b.norm().clamp_min(1e-30)).item()
                ac,bc = a-a.mean(),b-b.mean()
                pcc = ((ac*bc).sum()/(ac.norm()*bc.norm())).item()
                record['cpu_errors'].append({'nrmse':nrmse,'pcc':pcc})
            if repetitions > 1:
                record['warm_samples_ms'] = {name:values[1:] for name,values in times.items()}
                record['warm_median_ms'] = {name:statistics.median(values[1:]) for name,values in times.items()}
            report['cases'].append(record)
            torch.save({'actual':observed,'cpu':[cpu.detach(),gate.grad,up.grad]},root/f'evidence_{rows}_{width}_{kind}.pt')
            (root/'result.json').write_text(json.dumps(report,indent=2))
            assert all(record['native_exact']),record
            assert all(e['nrmse'] <= 0.01 and e['pcc'] >= 0.9999 for e in record['cpu_errors']),record
        report['program_dispatches'] = {'forward':{'fused':1,'separate':2},'backward':{'fused':1,'separate':3}}
        report['timing_scope'] = '32x2816 segment, synchronized TTML forward/backward, Watcher enabled; fused work is spread across worker cores, previous SiLU uses one core; not whole-model speedup'
        report['passed'] = True
    finally:
        context.reset_graph()
        ttml.close_device_mesh()
        report['device_session_seconds'] = time.monotonic()-start
        (root/'result.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
