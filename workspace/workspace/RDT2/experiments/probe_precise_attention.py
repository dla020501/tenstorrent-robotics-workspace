"""Same-input attention repair probe, independent of propagated projection error."""
def main():
    import os
    os.environ['TT_VISIBLE_DEVICES']='5';os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'
    import torch,ttnn,ttml
    from pathlib import Path
    from ttml.common.utils import no_grad
    from tenstorrent.native_program import NativeProgram
    from tenstorrent.verify_fusion_device import device_handles
    from experiments.rdt2_sim.precise_frozen_attention import attend
    torch.set_num_threads(4);root=Path('/data/s2/minseok/rdt2-assets/evidence/qwen_repair_20261112');assert not (root/'precise_attention_outputs.pt').exists()
    data=torch.load(root/'nonlinear_ops.pt',weights_only=True)['attention'];outputs={}
    assert not device_handles();ctx=ttml.autograd.AutoContext.get_instance();ctx.open_device([1,1],[0]);assert device_handles()==[5];device=ctx.get_device()
    for name,case in data.items():
        values=[ttml.autograd.create_tensor(ttnn.from_torch(case[key],dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device),False) for key in ['q','k','v']]
        mask=ttnn.from_torch(case['mask'].float(),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
        q=case['q'];length=q.shape[-2];width=length*q.shape[1]
        programs=tuple(NativeProgram(Path('outputs/tenstorrent/fusion_compile')/f'fp32_softmax_{phase}_{width}_{length}.json') for phase in ['forward','backward'])
        with no_grad():out=attend(*values,mask,programs)
        outputs[name]=ttnn.to_torch(out.get_value(ttml.autograd.PreferredPrecision.NATIVE)).float();ctx.reset_graph()
    torch.save(outputs,root/'precise_attention_outputs.pt');ctx.reset_graph();ttml.close_device_mesh()


if __name__=='__main__':main()
