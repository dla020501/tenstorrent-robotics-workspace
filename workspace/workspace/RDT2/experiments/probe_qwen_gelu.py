"""Same-input BF16 GELU versus a single final BF16 cast of FP32 GELU."""
def main():
    import os
    os.environ['TT_VISIBLE_DEVICES']='5';os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'
    import torch,ttnn,ttml
    from pathlib import Path
    from tenstorrent.verify_fusion_device import device_handles
    root=Path('/data/s2/minseok/rdt2-assets/evidence/qwen_repair_20261112');assert not (root/'gelu_probe.pt').exists()
    data=torch.load(root/'nonlinear_ops.pt',weights_only=True)['linear'];x=data['vision.merger.mlp.0']
    assert not device_handles();ctx=ttml.autograd.AutoContext.get_instance();ctx.open_device([1,1],[0]);assert device_handles()==[5]
    value=ttnn.from_torch(x,dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=ctx.get_device())
    out=ttnn.typecast(ttnn.gelu(value,variant=ttnn.GeluVariant.Accurate),ttnn.bfloat16)
    torch.save(ttnn.to_torch(out).float(),root/'gelu_probe.pt');ctx.reset_graph();ttml.close_device_mesh()


if __name__=='__main__':main()
