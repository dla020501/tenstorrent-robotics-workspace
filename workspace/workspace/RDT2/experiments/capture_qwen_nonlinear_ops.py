"""Same-input probes for attention, SwiGLU and merger GELU after SFPU projections."""
import json
from pathlib import Path


def capture_attention(q,k,v,mask):
    import ttnn,ttml
    out=original_attention(q,k,v,mask)
    kind='vision_attention' if q.get_value(ttml.autograd.PreferredPrecision.NATIVE).shape[1]==16 else 'language_attention'
    if kind not in attention_records:
        attention_records[kind]={name:ttnn.to_torch(value.get_value(ttml.autograd.PreferredPrecision.NATIVE)).float()
            for name,value in [('q',q),('k',k),('v',v),('out',out)]}
        attention_records[kind]['mask']=ttnn.to_torch(mask).bool()
    return out


def native():
    import os
    os.environ['TT_VISIBLE_DEVICES']='5';os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'
    import torch,ttnn,ttml
    from PIL import Image
    from ttml.common.utils import no_grad
    from tenstorrent.fm_policy import NativeFMPolicy
    from tenstorrent.verify_fusion_device import device_handles
    from experiments.rdt2_sim import frozen_attention
    global original_attention,attention_records
    original_attention=frozen_attention.attend;attention_records={}
    frozen_attention.attend=capture_attention
    torch.set_num_threads(4);assets=Path('/data/s2/minseok/rdt2-assets');root=assets/'evidence/qwen_repair_20261112'
    assert not (root/'nonlinear_ops.pt').exists();fixture=torch.load(assets/'evidence/real_training_math_20261112/failure_cpu.pt',weights_only=True)
    assert not device_handles();ctx=ttml.autograd.AutoContext.get_instance();ctx.open_device([1,1],[0]);assert device_handles()==[5]
    policy=NativeFMPolicy(ctx.get_device(),weights=torch.load(assets/'evidence/cpu_reactive_teacher_20261108/weights_step_000250.pt',weights_only=True,mmap=True))
    policy.conditioner.vision.__class__=CaptureVision;policy.conditioner.language.__class__=CaptureLanguage
    policy.conditioner.vision.records={};policy.conditioner.language.records={}
    raw=policy.prepare_inputs(Image.open(fixture['item']['case']['image']).convert('RGB'),fixture['item']['instruction'])
    with no_grad():policy.conditioner.forward(raw,return_cache=True)
    torch.save({'attention':attention_records,'linear':{**policy.conditioner.vision.records,**policy.conditioner.language.records}},root/'nonlinear_ops.pt')
    ctx.reset_graph();ttml.close_device_mesh()


def install():
    global CaptureVision,CaptureLanguage
    import ttnn,ttml
    from experiments.rdt2_sim.precise_frozen_conditioner import SFPUFrozenVision,SFPUFrozenLanguage
    class CaptureVision(SFPUFrozenVision):
        def linear(self,x,prefix):
            out=super().linear(x,prefix)
            if prefix in ['blocks.0.mlp.gate_proj','blocks.0.mlp.up_proj','merger.mlp.0']:
                self.records['vision.'+prefix]=ttnn.to_torch(out.get_value(ttml.autograd.PreferredPrecision.NATIVE)).float()
            if prefix in ['blocks.0.mlp.down_proj','merger.mlp.2']:
                self.records['vision.'+prefix+'.input']=ttnn.to_torch(x.get_value(ttml.autograd.PreferredPrecision.NATIVE)).float()
            return out
    class CaptureLanguage(SFPUFrozenLanguage):
        def linear(self,x,prefix):
            out=super().linear(x,prefix)
            if prefix in ['model.layers.0.mlp.gate_proj','model.layers.0.mlp.up_proj']:
                self.records[prefix]=ttnn.to_torch(out.get_value(ttml.autograd.PreferredPrecision.NATIVE)).float()
            if prefix=='model.layers.0.mlp.down_proj':
                self.records[prefix+'.input']=ttnn.to_torch(x.get_value(ttml.autograd.PreferredPrecision.NATIVE)).float()
            return out


def cpu():
    from tenstorrent.offline_devices import deny_npu_access
    deny_npu_access()
    import torch
    from torch.nn.attention import sdpa_kernel,SDPBackend
    torch.set_num_threads(16);root=Path('/data/s2/minseok/rdt2-assets/evidence/qwen_repair_20261112')
    data=torch.load(root/'nonlinear_ops.pt',weights_only=True);rows=[]
    for name,item in data['attention'].items():
        q,k,v=[item[key].bfloat16() for key in ['q','k','v']]
        repeat=q.shape[1]//k.shape[1]
        k=k.repeat_interleave(repeat,dim=1);v=v.repeat_interleave(repeat,dim=1)
        with sdpa_kernel(SDPBackend.MATH):expected=torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=item['mask'])
        actual=item['out'];diff=actual.double()-expected.double()
        rows.append({'name':name,'nrmse':float(diff.norm()/expected.double().norm()),'max_abs':float(diff.abs().max())})
    for prefix in ['vision.blocks.0','model.layers.0']:
        gate=data['linear'][prefix+'.mlp.gate_proj'].bfloat16();up=data['linear'][prefix+'.mlp.up_proj'].bfloat16()
        expected=(torch.nn.functional.silu(gate)*up).float();actual=data['linear'][prefix+'.mlp.down_proj.input']
        rows.append({'name':prefix+'.swiglu','nrmse':float((actual.double()-expected.double()).norm()/expected.double().norm()),'max_abs':float((actual-expected).abs().max())})
    expected=torch.nn.functional.gelu(data['linear']['vision.merger.mlp.0'].bfloat16()).float()
    actual=data['linear']['vision.merger.mlp.2.input']
    rows.append({'name':'vision.merger.gelu','nrmse':float((actual.double()-expected.double()).norm()/expected.double().norm()),'max_abs':float((actual-expected).abs().max())})
    (root/'nonlinear_comparison.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows,indent=2))
