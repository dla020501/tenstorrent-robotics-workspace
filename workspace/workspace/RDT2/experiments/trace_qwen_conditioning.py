"""Layer and first-block operation traces on the preserved failing observation."""
import json
from pathlib import Path


class CPUHook:
    def __init__(self, name, outputs):
        self.name, self.outputs = name, outputs

    def __call__(self, module, inputs, output):
        value = output[0] if isinstance(output, tuple) else output
        self.outputs[self.name] = value.detach().float().clone()


def cpu():
    from tenstorrent.offline_devices import deny_npu_access
    deny_npu_access()
    import torch
    from transformers import Qwen2_5_VLForConditionalGeneration
    torch.set_num_threads(16)
    assets=Path('/data/s2/minseok/rdt2-assets');root=assets/'evidence/qwen_repair_20261112';root.mkdir(exist_ok=True)
    assert not (root/'cpu_trace.pt').exists()
    fixture=torch.load(assets/'evidence/real_training_math_20261112/failure_cpu.pt',weights_only=True)
    model=Qwen2_5_VLForConditionalGeneration.from_pretrained(assets/'rdt2_vq',local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().requires_grad_(False)
    outputs={};handles=[]
    for name,module in model.named_modules():
        if name in ['visual.patch_embed','visual.merger'] or name.startswith('visual.blocks.0.') or name.startswith('model.layers.0.') or (name.startswith('visual.blocks.') and name.count('.')==2) or (name.startswith('model.layers.') and name.count('.')==2):
            handles.append(module.register_forward_hook(CPUHook(name,outputs)))
    with torch.inference_mode():model(**fixture['item']['raw_inputs'],use_cache=True)
    window=model.visual.get_window_index(fixture['item']['raw_inputs']['image_grid_thw'])[0]
    outputs['visual.patch_embed']=outputs['visual.patch_embed'].reshape(-1,4,1280)[window].reshape(-1,1280)
    torch.save(outputs,root/'cpu_trace.pt')
    print('CPU trace saved',len(outputs),flush=True)


def native():
    import os
    os.environ['TT_VISIBLE_DEVICES']='5';os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal';os.environ.pop('TT_METAL_WATCHER',None)
    import torch,ttnn,ttml
    from PIL import Image
    from ttml.common.utils import no_grad
    from tenstorrent.fm_policy import NativeFMPolicy
    from tenstorrent.verify_fusion_device import device_handles
    from experiments.rdt2_sim.frozen_attention import MatrixCoreAttentionVision,MatrixCoreAttentionLanguage
    torch.set_num_threads(4)
    assets=Path('/data/s2/minseok/rdt2-assets');root=assets/'evidence/qwen_repair_20261112';assert not (root/'native_trace.pt').exists()
    fixture=torch.load(assets/'evidence/real_training_math_20261112/failure_cpu.pt',weights_only=True)
    assert not device_handles();context=ttml.autograd.AutoContext.get_instance();context.open_device([1,1],[0]);assert device_handles()==[5]
    policy=NativeFMPolicy(context.get_device(),weights=torch.load(assets/'evidence/cpu_reactive_teacher_20261108/weights_step_000250.pt',weights_only=True,mmap=True))
    policy.conditioner.vision.__class__=TraceVision;policy.conditioner.language.__class__=TraceLanguage
    policy.conditioner.vision.outputs={};policy.conditioner.language.outputs={}
    raw=policy.prepare_inputs(Image.open(fixture['item']['case']['image']).convert('RGB'),fixture['item']['instruction'])
    with no_grad():_,cache,features,length=policy.conditioner.forward(raw,return_cache=True)
    outputs={**policy.conditioner.vision.outputs,**policy.conditioner.language.outputs}
    outputs['visual.patch_embed']=ttnn.to_torch(policy.conditioner.vision.trace['patch'].get_value(ttml.autograd.PreferredPrecision.NATIVE)).float().reshape(-1,1280)
    outputs['visual.merger']=ttnn.to_torch(features.get_value(ttml.autograd.PreferredPrecision.NATIVE)).float().reshape(-1,3584)
    torch.save(outputs,root/'native_trace.pt');context.reset_graph();ttml.close_device_mesh()
    expected=torch.load(root/'cpu_trace.pt',weights_only=True)
    comparisons=[]
    for name,value in outputs.items():
        if name not in expected:continue
        ref=expected[name]
        value=value.reshape(-1,value.shape[-1])[:ref.reshape(-1,ref.shape[-1]).shape[0]];ref=ref.reshape_as(value)
        comparisons.append({'name':name,'nrmse':float((value.double()-ref.double()).norm()/ref.double().norm()),'max_abs':float((value-ref).abs().max())})
    (root/'trace_comparison.json').write_text(json.dumps(comparisons,indent=2)+'\n')
    print(json.dumps(comparisons,indent=2),flush=True)


def install_trace_classes():
    global TraceVision,TraceLanguage
    import ttnn,ttml
    from experiments.rdt2_sim.frozen_attention import MatrixCoreAttentionVision,MatrixCoreAttentionLanguage
    class TraceVision(MatrixCoreAttentionVision):
        def linear(self,x,prefix):
            out=super().linear(x,prefix)
            if prefix.startswith('blocks.0.'):
                self.outputs['visual.'+prefix]=ttnn.to_torch(out.get_value(ttml.autograd.PreferredPrecision.NATIVE)).float()
            return out

        def norm(self,x,prefix):
            out=super().norm(x,prefix)
            if prefix.startswith('blocks.0.'):
                self.outputs['visual.'+prefix]=ttnn.to_torch(out.get_value(ttml.autograd.PreferredPrecision.NATIVE)).float()
            return out

        def block(self,*args,**kwargs):
            out=super().block(*args,**kwargs);layer=args[2]
            self.outputs[f'visual.blocks.{layer}']=ttnn.to_torch(out.get_value(ttml.autograd.PreferredPrecision.NATIVE)).float()
            return out

    class TraceLanguage(MatrixCoreAttentionLanguage):
        def linear(self,x,prefix):
            out=super().linear(x,prefix)
            if prefix.startswith('model.layers.0.'):
                self.outputs[prefix]=ttnn.to_torch(out.get_value(ttml.autograd.PreferredPrecision.NATIVE)).float()
            return out

        def norm(self,x,prefix):
            out=super().norm(x,prefix)
            if prefix.startswith('model.layers.0.'):
                self.outputs[prefix]=ttnn.to_torch(out.get_value(ttml.autograd.PreferredPrecision.NATIVE)).float()
            return out

        def block(self,*args,**kwargs):
            out,pair=super().block(*args,**kwargs);layer=args[2]
            self.outputs[f'model.layers.{layer}']=ttnn.to_torch(out.get_value(ttml.autograd.PreferredPrecision.NATIVE)).float()
            return out,pair
