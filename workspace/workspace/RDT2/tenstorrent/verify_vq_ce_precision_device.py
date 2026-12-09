"""CE VJP precision on real training logits and a small masked-vocab fixture."""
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
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    assets=Path('/data/s2/minseok/rdt2-assets/evidence');root=assets/'vq_ce_precision_device';root.mkdir(exist_ok=True)
    data=torch.load(assets/'vq_global_mixed_reference/evidence.pt',weights_only=True,mmap=True)
    sdk=Path('/workspace/repos/tt-metal/tt-train/sources/ttml')
    sources=[Path(__file__),sdk/'metal/ops/cross_entropy_bw/device/kernels/compute/cross_entropy_bw_kernel.cpp',
        sdk/'metal/ops/cross_entropy_bw/device/cross_entropy_bw_program_factory.cpp',
        Path('/workspace/state/rdt2/metal-build/tt-train/sources/ttml/_ttml.abi3.so')]
    report={'passed':False,'scope':__doc__,'pid':os.getpid(),'restricted_pci_device':5,'cases':[],
        'thresholds':{'gradient_nrmse':0.0001,'gradient_cosine':0.9999999,'loss_atol':0.02,'loss_rtol':0.005},
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        'original_cpu_gradient_gates_waived':False}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        assert device_handles()==[5]
        for micro in [0,1,2,3]:
            if micro==3:
                torch.manual_seed(20261105)
                logits=torch.randn(7,513).bfloat16()
                targets=torch.tensor([0,1,127,255,256,511,512])
            else:
                boundary=torch.load(assets/f'vq_global_mixed_device_pre_ce_fp32/boundaries_{min(micro,1)}.pt',weights_only=True,mmap=True)
                logits=boundary['logits'].detach().clone()
                if micro==2:logits.zero_()
                labels=data['raw_inputs'][min(micro,1)]['labels'][0,1:];targets=labels[labels!=-100]
            logits.requires_grad_()
            expected=torch.nn.functional.cross_entropy(logits.float(),targets);expected.backward()
            value=ttml.autograd.Tensor.from_numpy(logits.detach().float().reshape(1,1,*logits.shape).numpy(),ttnn.TILE_LAYOUT,ttnn.bfloat16)
            value.set_requires_grad(True)
            target=ttml.autograd.Tensor.from_numpy(targets.reshape(1,-1).to(torch.uint32).numpy(),ttnn.ROW_MAJOR_LAYOUT,ttnn.uint32)
            target.set_requires_grad(False)
            loss=ttml.ops.loss.cross_entropy_loss(value,target);loss.backward(False)
            actual=ttnn.to_torch(value.get_grad()).reshape_as(logits)
            a,b=actual.double().flatten(),logits.grad.double().flatten()
            record={'microbatch':micro,'zero_logits':micro==2,'shape':list(logits.shape),
                'gradient_nrmse':float((a-b).norm()/b.norm()),'gradient_cosine':float((a@b)/(a.norm()*b.norm())),
                'native_loss':float(loss.to_numpy(ttnn.float32).reshape(-1)[0]),'cpu_loss':float(expected.detach())}
            report['cases'].append(record);print(record,flush=True)
            torch.save({'actual_gradient':actual,'expected_gradient':logits.grad},root/f'gradient_{micro}.pt')
            result.write_text(json.dumps(report,indent=2));context.reset_graph()
        report['passed']=all(c['gradient_nrmse']<=0.0001 and c['gradient_cosine']>=0.9999999 and
            abs(c['native_loss']-c['cpu_loss'])<=0.02+0.005*abs(c['cpu_loss']) for c in report['cases'])
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')
    assert report['passed'],report['cases']


if __name__=='__main__':main()
