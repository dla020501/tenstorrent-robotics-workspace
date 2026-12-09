"""Probe matrix-core projection packing/bias versus CPU on identical inputs."""
import json
from pathlib import Path


def cpu():
    from tenstorrent.offline_devices import deny_npu_access
    deny_npu_access()
    import torch
    from transformers import Qwen2_5_VLForConditionalGeneration
    torch.set_num_threads(16)
    assets=Path('/data/s2/minseok/rdt2-assets');root=assets/'evidence/qwen_repair_20261112'
    d=torch.load(root/'native_trace.pt',weights_only=True)
    model=Qwen2_5_VLForConditionalGeneration.from_pretrained(assets/'rdt2_vq',local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().requires_grad_(False)
    cases=[]
    for prefix,module,inputs in [('vision_qkv',model.visual.blocks[0].attn.qkv,d['visual.blocks.0.norm1']),
        ('language_q',model.model.layers[0].self_attn.q_proj,d['model.layers.0.input_layernorm'])]:
        x=inputs.bfloat16().reshape(-1,module.in_features)
        with torch.no_grad():
            expected=module(x);float_expected=torch.nn.functional.linear(x.float(),module.weight.float(),module.bias.float() if module.bias is not None else None)
        cases.append(dict(name=prefix,x=x,weight=module.weight.detach(),bias=module.bias.detach() if module.bias is not None else None,
            expected=expected,float_expected=float_expected))
    torch.save(cases,root/'projection_cpu.pt')


def native():
    import os
    os.environ['TT_VISIBLE_DEVICES']='5';os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'
    import torch,ttnn,ttml
    from tenstorrent.verify_fusion_device import device_handles
    torch.set_num_threads(4);root=Path('/data/s2/minseok/rdt2-assets/evidence/qwen_repair_20261112')
    assert not (root/'projection_probe.json').exists();assert not device_handles()
    ctx=ttml.autograd.AutoContext.get_instance();ctx.open_device([1,1],[0]);assert device_handles()==[5];device=ctx.get_device()
    cfg=ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4,math_approx_mode=False,fp32_dest_acc_en=True,packer_l1_acc=False)
    rows=[]
    for case in torch.load(root/'projection_cpu.pt',weights_only=True):
        x=ttnn.from_torch(case['x'].reshape(1,1,*case['x'].shape),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device)
        w=ttnn.from_torch(case['weight'].reshape(1,1,*case['weight'].shape),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device)
        b=ttnn.from_torch(case['bias'].reshape(1,1,1,-1),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device) if case['bias'] is not None else None
        baseline=ttnn.linear(x,w,bias=b,transpose_b=True,dtype=ttnn.float32,compute_kernel_config=cfg,core_grid=ttnn.CoreGrid(x=8,y=8))
        nobias=ttnn.linear(x,w,transpose_b=True,dtype=ttnn.float32,compute_kernel_config=cfg,core_grid=ttnn.CoreGrid(x=8,y=8))
        separate=ttnn.add(nobias,ttnn.typecast(b,ttnn.float32)) if b is not None else nobias
        directbf16=ttnn.linear(x,w,bias=b,transpose_b=True,dtype=ttnn.bfloat16,compute_kernel_config=cfg,core_grid=ttnn.CoreGrid(x=8,y=8))
        for label,value in [('fused_fp32',baseline),('separate_fp32',separate),('direct_bf16',directbf16)]:
            a=ttnn.to_torch(value).reshape_as(case['expected']).float();expected=case['expected'].float()
            cast=ttnn.to_torch(ttnn.typecast(value,ttnn.bfloat16)).reshape_as(expected).float()
            rows.append(dict(case=case['name'],variant=label,nrmse=float((cast.double()-expected.double()).norm()/expected.double().norm()),
                float_nrmse=float((a.double()-case['float_expected'].double()).norm()/case['float_expected'].double().norm()),
                exact_fraction=float((cast==expected).float().mean()),
                cpu_cast_exact_fraction=float((a.bfloat16().float()==expected).float().mean())))
    (root/'projection_probe.json').write_text(json.dumps(rows,indent=2)+'\n');ctx.reset_graph();ttml.close_device_mesh();print(json.dumps(rows,indent=2))


def precise():
    import os
    os.environ['TT_VISIBLE_DEVICES']='5';os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'
    import torch,ttnn,ttml
    from tenstorrent.verify_fusion_device import device_handles
    from tenstorrent.split_high_product import high_product
    from tenstorrent.sfpu_linear import linear
    torch.set_num_threads(4);root=Path('/data/s2/minseok/rdt2-assets/evidence/qwen_repair_20261112')
    assert not (root/'projection_precise.json').exists();assert not device_handles()
    ctx=ttml.autograd.AutoContext.get_instance();ctx.open_device([1,1],[0]);assert device_handles()==[5];device=ctx.get_device()
    cfg=ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4,math_approx_mode=False,fp32_dest_acc_en=True,packer_l1_acc=False)
    rows=[]
    for case in torch.load(root/'projection_cpu.pt',weights_only=True):
        x=ttnn.from_torch(case['x'].reshape(1,1,*case['x'].shape),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device)
        w=ttnn.from_torch(case['weight'].reshape(1,1,*case['weight'].shape),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device)
        b=ttnn.from_torch(case['bias'].reshape(1,1,1,-1),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device) if case['bias'] is not None else None
        product=high_product(x,ttnn.transpose(w,-1,-2),cfg)
        if b is not None:product=ttnn.add(product,ttnn.typecast(b,ttnn.float32))
        for label,value in [('split_high',ttnn.typecast(product,ttnn.bfloat16)),('sfpu',linear(x,w,b))]:
            a=ttnn.to_torch(value).float().reshape_as(case['expected']);expected=case['expected'].float()
            rows.append(dict(case=case['name'],variant=label,nrmse=float((a.double()-expected.double()).norm()/expected.double().norm()),exact_fraction=float((a==expected).float().mean())))
    (root/'projection_precise.json').write_text(json.dumps(rows,indent=2)+'\n');ctx.reset_graph();ttml.close_device_mesh();print(json.dumps(rows,indent=2))
