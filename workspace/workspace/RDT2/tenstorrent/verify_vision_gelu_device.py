"""Independent FP32 exact-GELU VJP, including the SDK's BF16 saturation region."""
import hashlib
import json
import os
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'
os.environ['TT_METAL_WATCHER']='1'

import torch
import ttnn
import ttml
from tenstorrent.vision_fp32 import VisionGELU
from tenstorrent.verify_vision_fp32_device import error
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4);torch.manual_seed(20261105)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/qwen_vision_fp32')
    report={'passed':False,'pid':os.getpid(),'scope':__doc__,'restricted_pci_device':5,
        'gradient_nrmse_limit':1e-6,'max_abs_limit':1e-5,'source_sha256':
        {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path('tenstorrent/vision_fp32.py')]}}
    result=root/'gelu_result.json';result.write_text(json.dumps(report,indent=2))
    x=torch.linspace(-14,14,32*5120).reshape(1,1,32,5120).requires_grad_()
    seed=torch.randn_like(x)
    y=torch.nn.functional.gelu(x);y.backward(seed)
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();context.open_device([1,1],[0])
    try:
        device=context.get_device();report['opened_device_files']=device_handles();assert report['opened_device_files']==[5]
        leaf=ttml.autograd.Tensor.from_numpy(x.detach().numpy(),ttnn.TILE_LAYOUT,ttnn.float32);leaf.set_requires_grad(True)
        native_seed=ttnn.from_torch(seed,dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
        output=VisionGELU.apply(leaf);output.set_grad(native_seed);output.backward(False)
        actual=ttnn.to_torch(leaf.get_grad())
        legacy=ttnn.to_torch(ttnn.gelu_bw(native_seed,leaf.get_value(ttml.autograd.PreferredPrecision.NATIVE),variant=ttnn.GeluVariant.Accurate)[0])
        report['forward']=error(torch.from_numpy(output.to_numpy(ttnn.float32)),y.detach())
        report['native_fp32_backward']=error(actual,x.grad)
        report['sdk_accurate_backward']=error(legacy,x.grad)
        torch.save({'inputs':x.detach(),'seed':seed,'expected':x.grad,'actual':actual,'sdk_accurate':legacy},root/'gelu.pt')
        assert report['native_fp32_backward']['nrmse']<=1e-6 and report['native_fp32_backward']['max_abs']<=1e-5
        report['passed']=True
    finally:
        context.reset_graph();ttml.close_device_mesh();result.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
