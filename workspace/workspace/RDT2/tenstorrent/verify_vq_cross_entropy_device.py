"""Native full-vocabulary CE and logit VJP on original supervised VQ logits.

This isolates the SDK loss, not a native VQ conditioning or training step.
The original objective upcasts CE to FP32; the SDK returns a BF16 scalar,
whose quantization is explicitly measured against the original FP32 loss.
"""
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES'] = '5'
os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'

import torch
import ttnn
import ttml
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4)
    e = torch.load('/data/s2/minseok/rdt2-assets/evidence/vq_training_reference/evidence.pt',weights_only=True,mmap=True)
    root = Path('outputs/tenstorrent/vq_cross_entropy_device')
    root.mkdir(exist_ok=True)
    report = {'passed':False,'pid':os.getpid(),'restricted_pci_device':5,'scope':__doc__,
              'thresholds':{'loss_atol':0.02,'loss_rtol':0.005,'gradient_nrmse':0.01,'gradient_cosine':0.9999},
              'cases':[]}
    (root/'result.json').write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context = ttml.autograd.AutoContext.get_instance()
    start = time.monotonic()
    context.open_device([1,1],[0])
    try:
        assert device_handles() == [5]
        for zero in [False,True]:
            logits = torch.zeros_like(e['logits']) if zero else e['logits'].clone()
            logits.requires_grad_()
            expected = torch.nn.functional.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),e['targets'])
            expected.backward()
            value = ttml.autograd.Tensor.from_numpy(logits.detach().float().reshape(1,1,*logits.shape[1:]).numpy(),ttnn.TILE_LAYOUT,ttnn.bfloat16)
            value.set_requires_grad(True)
            target = ttml.autograd.Tensor.from_numpy(e['targets'].reshape(1,-1).to(torch.uint32).numpy(),ttnn.ROW_MAJOR_LAYOUT,ttnn.uint32)
            target.set_requires_grad(False)
            loss = ttml.ops.loss.cross_entropy_loss(value,target)
            observed = torch.from_numpy(loss.to_numpy(ttnn.float32)).reshape(())
            loss.backward(False)
            gradient = ttnn.to_torch(value.get_grad()).reshape_as(logits)
            a,b = gradient.double().flatten(),logits.grad.double().flatten()
            error = ((a-b).norm()/b.norm()).item()
            cosine = torch.nn.functional.cosine_similarity(a,b,dim=0).item()
            report['cases'].append({'zero_logits':zero,'shape':list(logits.shape),'loss':observed.item(),
                    'expected_loss':expected.item(),'loss_absolute_error':abs(observed.item()-expected.item()),
                    'gradient_nrmse':error,'gradient_cosine':cosine,'loss_dtype':str(loss.get_value(ttml.autograd.PreferredPrecision.NATIVE).dtype)})
            torch.save({'actual_loss':observed,'expected_loss':expected.detach(),'actual_gradient':gradient,
                        'expected_gradient':logits.grad},root/f'evidence_{zero}.pt')
            (root/'result.json').write_text(json.dumps(report,indent=2))
            torch.testing.assert_close(observed,expected.detach(),atol=0.02,rtol=0.005)
            assert error <= 0.01 and cosine >= 0.9999,report['cases'][-1]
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
