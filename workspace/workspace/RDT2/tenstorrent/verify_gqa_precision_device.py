"""Independent Math-SDPA GQA VJPs at the actual 416-token language shape."""
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'

import torch
import ttnn
import ttml
from torch.nn.attention import SDPBackend,sdpa_kernel
from tenstorrent.native_program import NativeProgram
from tenstorrent.ttml_qwen_vision import VisionSDPA
from tenstorrent.verify_fusion_device import device_handles


def error(actual,expected):
    a,b=actual.double().flatten(),expected.double().flatten()
    return {'nrmse':float((a-b).norm()/b.norm().clamp_min(1e-30)),
        'cosine':float((a@b)/(a.norm()*b.norm()).clamp_min(1e-30))}


def main():
    torch.set_num_threads(4);torch.manual_seed(20261105)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/qwen_gqa_precision_device');root.mkdir(exist_ok=True)
    baseline=root.parent/'vq_global_mixed_device_ce_only/ttml_qwen_vision.py'
    spec=importlib.util.spec_from_file_location('qwen_vision_before_gqa_cast',baseline)
    before=importlib.util.module_from_spec(spec);spec.loader.exec_module(before)
    report={'passed':False,'pid':os.getpid(),'scope':__doc__,'restricted_pci_device':5,'cases':[],
        'thresholds':{'bf16_gradient_nrmse':0.001,'bf16_cosine':0.999999,'fp32_gradient_nrmse':0.0001},
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),Path('tenstorrent/ttml_qwen_vision.py'),baseline]},'original_cpu_gradient_gates_waived':False}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    programs=tuple(NativeProgram(Path('outputs/tenstorrent/fusion_compile')/f'fp32_softmax_{name}_11648_416.json')
        for name in ['forward','backward'])
    inputs=[torch.randn(1,heads,416,128).bfloat16() for heads in [28,4,4]]
    base_seed=torch.randn_like(inputs[0]);mask_cpu=torch.ones(1,1,416,416,dtype=torch.bool).tril()
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        assert device_handles()==[5];device=context.get_device()
        mask=ttnn.from_torch(mask_cpu.float(),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
        for dtype,native_dtype in [(torch.bfloat16,ttnn.bfloat16),(torch.float32,ttnn.float32)]:
            cpu=[x.to(dtype).detach().requires_grad_() for x in inputs];seed=base_seed.to(dtype)
            with sdpa_kernel(SDPBackend.MATH):
                expected=torch.nn.functional.scaled_dot_product_attention(*cpu,is_causal=True,enable_gqa=True)
                expected.backward(seed)
            observed={}
            for name,operation in [('before',before.VisionSDPA),('after',VisionSDPA)]:
                values=[ttml.autograd.Tensor.from_numpy(x.detach().float().numpy(),ttnn.TILE_LAYOUT,native_dtype) for x in cpu]
                for x in values:x.set_requires_grad(True)
                y=operation.apply(*values,mask,programs)
                actual=ttnn.to_torch(y.get_value(ttml.autograd.PreferredPrecision.NATIVE))
                y.set_grad(ttnn.from_torch(seed,dtype=native_dtype,layout=ttnn.TILE_LAYOUT,device=device));y.backward(False)
                grads=[ttnn.to_torch(x.get_grad()) for x in values]
                record={'dtype':str(dtype),'implementation':name,'forward':error(actual,expected.detach()),
                    'gradients':{n:error(a,b.grad) for n,a,b in zip(['q','k','v'],grads,cpu)}}
                report['cases'].append(record);observed[name]=(actual,grads)
                result.write_text(json.dumps(report,indent=2));print(record,flush=True);context.reset_graph()
            assert torch.equal(observed['before'][0],observed['after'][0])
            assert torch.equal(observed['before'][1][0],observed['after'][1][0])
            if dtype==torch.float32:assert all(torch.equal(a,b) for a,b in zip(observed['before'][1],observed['after'][1]))
        report['passed']=all(all(e['nrmse']<=(0.001 if c['dtype']=='torch.bfloat16' else 0.0001) and
            e['cosine']>=0.999999 for e in c['gradients'].values()) for c in report['cases'] if c['implementation']=='after')
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')
    assert report['passed'],report['cases']


if __name__=='__main__':main()
