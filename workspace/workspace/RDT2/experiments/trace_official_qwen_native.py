"""Isolated first-operation trace; never edits or interrupts the PCI5 trainer.

Run only after the user authorizes the additional idle PCI6 device. Host
readbacks are diagnostic evidence, never inputs to subsequent neural ops.
"""
import os
os.environ['TT_VISIBLE_DEVICES'] = '6'
os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'

import hashlib
import json
import subprocess
import time
from pathlib import Path

import torch
import ttnn
import ttml
from safetensors import safe_open
from ttml.common.utils import no_grad
from transformers import Qwen2_5_VLConfig

from tenstorrent.official_recipe_conditioner import OfficialRecipeQwenConditioner
from tenstorrent.ttml_qwen_language import TTMLQwenLanguage
from tenstorrent.ttml_qwen_vision import TTMLQwenVision, VisionSDPA


def host(value):
    return ttnn.to_torch(value.get_value(ttml.autograd.PreferredPrecision.NATIVE)).detach().clone()


class CaptureAttention:
    def __init__(self, original):
        self.original, self.outputs = original, {}

    def __call__(self,ctx,q,k,v,mask,programs):
        label = 'vision' if q.get_value(ttml.autograd.PreferredPrecision.NATIVE).shape[-1] == 80 else 'language'
        capture = label not in self.outputs
        if capture:
            self.outputs[label] = {'q':host(q),'k':host(k),'v':host(v),'mask':ttnn.to_torch(mask).clone()}
        out = self.original(ctx,q,k,v,mask,programs)
        if capture:
            self.outputs[label]['out'] = ttnn.to_torch(out).clone()
        return out


class TraceVision(TTMLQwenVision):
    def norm(self,x,prefix):
        out = super().norm(x,prefix)
        if prefix.startswith('blocks.0.'):
            self.outputs['visual.'+prefix+'.input'] = host(x)
            self.outputs['visual.'+prefix] = host(out)
        return out

    def linear(self,x,prefix):
        out = super().linear(x,prefix)
        if prefix.startswith('blocks.0.'):
            self.outputs['visual.'+prefix+'.input'] = host(x)
            self.outputs['visual.'+prefix] = host(out)
        return out

    def block(self,x,unused_mask,layer,rotations,masks):
        out = super().block(x,unused_mask,layer,rotations,masks)
        self.outputs[f'visual.blocks.{layer}'] = host(out)
        return out


class TraceLanguage(TTMLQwenLanguage):
    def embed(self,tokens,vision,image_metadata):
        out = super().embed(tokens,vision,image_metadata)
        self.outputs['language.inputs_embeds'] = host(out)
        return out

    def norm(self,x,prefix):
        out = super().norm(x,prefix)
        if prefix.startswith('model.layers.0.'):
            self.outputs[prefix+'.input'] = host(x)
            self.outputs[prefix] = host(out)
        return out

    def linear(self,x,prefix):
        out = super().linear(x,prefix)
        if prefix.startswith('model.layers.0.'):
            self.outputs[prefix+'.input'] = host(x)
            self.outputs[prefix] = host(out)
        return out

    def block(self,x,unused_mask,layer,rotations,mask,return_cache=True,pack_cache=False):
        out,pair = super().block(x,unused_mask,layer,rotations,mask,True,False)
        self.outputs[f'model.layers.{layer}'] = host(out)
        return (out,pair) if return_cache else out


def main():
    root = Path('/data/s2/minseok/rdt2-assets/evidence/qwen_groot_repair_20261117')
    # The permission record is written by the orchestrator after an explicit
    # answer. Its absence prevents an accidental launch on another user's chip.
    permission = json.loads((root/'additional_device_authorization.json').read_text())
    assert permission['user_authorized_PCI'] == 6
    assert not (root/'native_trace.pt').exists()
    audit_code = "import os,json;from pathlib import Path;print(json.dumps([{'pid':int(p.name),'device':os.path.realpath(f)} for p in Path('/proc').iterdir() if p.name.isdigit() and (p/'fd').exists() for f in (p/'fd').iterdir() if os.path.realpath(f).startswith('/dev/tenstorrent/')]))"
    owners = json.loads(subprocess.run(['sudo','-n','python3','-c',audit_code],check=True,capture_output=True,text=True).stdout)
    assert not any(row['device']=='/dev/tenstorrent/6' for row in owners),owners
    (root/'native_before_open_audit.json').write_text(json.dumps(owners,indent=2)+'\n')
    torch.set_num_threads(4)
    source = Path('/data/s2/minseok/rdt2-assets/rdt2_vq')
    cfg = Qwen2_5_VLConfig.from_pretrained(source,local_files_only=True)
    index = json.loads((source/'model.safetensors.index.json').read_text())['weight_map']
    weights = {}
    for filename in sorted(set(index.values())):
        with safe_open(source/filename,framework='pt',device='cpu') as stream:
            for name in stream.keys():
                weights[name] = stream.get_tensor(name)
    cpu = torch.load(root/'trimmed_default.pt',weights_only=True,mmap=True)
    raw = cpu['raw']
    trainer = Path('/data/s2/minseok/rdt2-assets/evidence/official_recipe_20261116/native_registration.json')
    registered = json.loads(trainer.read_text())
    assert all(hashlib.file_digest(Path(name).open('rb'),'sha256').hexdigest()==sha for name,sha in registered['source_sha256'].items())
    context = ttml.autograd.AutoContext.get_instance()
    context.open_device([1,1],[0])
    opened = sorted({int(Path(os.path.realpath(f)).name) for f in Path('/proc/self/fd').iterdir()
                     if os.path.realpath(f).startswith('/dev/tenstorrent/')})
    assert opened == [6],opened
    model = OfficialRecipeQwenConditioner(cfg,weights)
    del weights
    model.vision.__class__ = TraceVision
    model.language.__class__ = TraceLanguage
    model.vision.outputs, model.language.outputs = {},{}
    for parameter in model.parameters.values():
        parameter.set_requires_grad(False)
    start = time.monotonic()
    attention = CaptureAttention(VisionSDPA.forward)
    VisionSDPA.forward = staticmethod(attention)
    with no_grad():
        _,cache,features,length = model.forward(raw,return_cache=True)
    cache = [tuple(host(value)[:,:,:length] for value in pair) for pair in cache[:14]]
    taps = {**model.vision.outputs,**model.language.outputs}
    taps['visual.patch_embed'] = host(model.vision.trace['patch'])
    taps['visual.merger'] = host(features)
    torch.save({'taps':taps,'cache':cache,'length':length,'attention':attention.outputs},root/'native_trace.pt')
    VisionSDPA.forward = staticmethod(attention.original)
    context.reset_graph()
    ttml.close_device_mesh()
    rows = []
    for layer,pair in enumerate(cache):
        for kind,value,expected in zip(['K','V'],pair,cpu['cache'][layer]):
            a,b = value.double(),expected.double()
            rows.append({'layer':layer,'kind':kind,'NRMSE':float((a-b).norm()/b.norm()),
                         'max_abs':float((a-b).abs().max())})
    assert all(hashlib.file_digest(Path(name).open('rb'),'sha256').hexdigest()==sha for name,sha in registered['source_sha256'].items())
    report = {'completed':True,'scope':'fresh PCI6 Qwen forward on first retained official augmented training input',
        'opened_PCI':opened,'seconds':time.monotonic()-start,'vs_official_CPU':rows,
        'live_training_sources_unchanged':True,'trainer_PID':registered['pid']}
    (root/'native_trace_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
