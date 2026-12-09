"""Production GELU forward and arbitrary VJP against CPU, BF16 and FP32."""
import os
os.environ['TT_VISIBLE_DEVICES']='5';os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'
import json
from pathlib import Path
import torch
import ttnn
import ttml
from tenstorrent.vision_fp32 import VisionGELU
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(8);root=Path('/data/s2/minseok/rdt2-assets/evidence/qwen_repair_20261112')
    path=root/'production_gelu_vjp.json';assert not path.exists()
    value=torch.load(root/'nonlinear_ops.pt',weights_only=True)['linear']['vision.merger.mlp.0']
    assert not device_handles();ctx=ttml.autograd.AutoContext.get_instance();ctx.open_device([1,1],[0]);assert device_handles()==[5]
    rows=[]
    for host_dtype,native_dtype,gate in [(torch.bfloat16,ttnn.bfloat16,1e-3),(torch.float32,ttnn.float32,1e-4)]:
        x=value.to(host_dtype).clone().requires_grad_();dy=torch.randn(x.shape,generator=torch.Generator().manual_seed(2026111202)).to(host_dtype)
        reference=torch.nn.functional.gelu(x);reference.backward(dy)
        native=ttml.autograd.Tensor.from_numpy(x.detach().float().numpy(),ttnn.TILE_LAYOUT,native_dtype);native.set_requires_grad(True)
        result=VisionGELU.apply(native)
        result.set_grad(ttnn.from_torch(dy.float(),dtype=native_dtype,layout=ttnn.TILE_LAYOUT,device=ctx.get_device()));result.backward(False)
        actual=ttnn.to_torch(result.get_value(ttml.autograd.PreferredPrecision.NATIVE)).float()
        grad=ttnn.to_torch(native.get_grad()).float();ref=reference.detach().float();expected=x.grad.float()
        assert torch.isfinite(actual).all() and torch.isfinite(grad).all()
        forward=float((actual.double()-ref.double()).norm()/ref.double().norm());backward=float((grad.double()-expected.double()).norm()/expected.double().norm())
        rows.append({'dtype':str(host_dtype),'forward_nrmse':forward,'arbitrary_vjp_nrmse':backward,'gradient_max_abs':float((grad-expected).abs().max()),'gate':gate,'passed':forward<=gate and backward<=gate})
        ctx.reset_graph()
    ctx.reset_graph();ttml.close_device_mesh()
    report={'completed':True,'passed':all(row['passed'] for row in rows),'scope':__doc__,'cases':rows}
    path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
