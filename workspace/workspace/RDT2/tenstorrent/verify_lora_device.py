"""Pinned PEFT BF16-autocast LoRA VJP and native-FP32 AdamW qualification."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES'] = '5'
os.environ['TT_METAL_RUNTIME_ROOT'] = '/workspace/repos/tt-metal'
sys.path.insert(0,'/workspace/state/rdt2/peft-python')

import torch
from peft.tuners.lora.layer import Linear
import ttnn
import ttml
from tenstorrent.ttml_lora import LoRAProjection,LoraAdapters
from tenstorrent.verify_fusion_device import device_handles


class FixedDropout(torch.nn.Module):
    def __init__(self,mask):
        super().__init__()
        self.mask = mask

    def forward(self,x):
        return x*self.mask


def error(actual,expected):
    a,b = actual.double().flatten(),expected.double().flatten()
    if not bool(b.any()):
        return {'nrmse':0.0 if not bool(a.any()) else float('inf'),'cosine':1.0 if not bool(a.any()) else 0.0}
    return {'nrmse':((a-b).norm()/b.norm()).item(),
            'cosine':torch.nn.functional.cosine_similarity(a,b,dim=0).item()}


def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261104)
    root = Path('outputs/tenstorrent/lora_device')
    root.mkdir(exist_ok=True)
    report = {'passed':False,'pid':os.getpid(),'restricted_pci_device':5,
              'reference':'Pinned PEFT 0.17.1, Transformers 4.51.3; CPU BF16 autocast',
              'thresholds':{'nrmse':0.01,'cosine':0.9999,'optimizer_atol':2e-6,'optimizer_rtol':5e-4},
              'source_sha256':hashlib.sha256(Path('tenstorrent/ttml_lora.py').read_bytes()).hexdigest(),
              'sdk_patch_sha256':hashlib.sha256(Path('tenstorrent/patches/ttml_native_precision_adamw.patch').read_bytes()).hexdigest(),
              'projection_cases':[]}
    (root/'result.json').write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context = ttml.autograd.AutoContext.get_instance()
    start = time.monotonic()
    context.open_device([1,1],[0])
    try:
        assert device_handles() == [5]
        device = context.get_device()
        for k,n,bias,zero_b in [(128,64,True,True),(128,64,False,False),
                                (3584,512,True,False),(1280,3420,False,False),(3420,1280,False,False)]:
            base = torch.nn.Linear(k,n,bias=bias).bfloat16().requires_grad_(False)
            model = Linear(base,'default',r=8,lora_alpha=8,lora_dropout=0.1,init_lora_weights='gaussian')
            a,b = model.lora_A['default'].float().weight,model.lora_B['default'].float().weight
            if not zero_b:
                torch.nn.init.normal_(b,std=0.01)
            x = torch.randn(1,32,k).bfloat16().requires_grad_()
            seed = torch.randn(1,32,n).bfloat16()
            value = ttml.autograd.Tensor.from_numpy(x.detach().float().reshape(1,1,32,k).numpy(),ttnn.TILE_LAYOUT,ttnn.bfloat16)
            value.set_requires_grad(True)
            # Exercise the production device RNG mask path, then share just
            # that nonlearned mask with the independent PEFT CPU oracle.
            sampler = LoraAdapters.__new__(LoraAdapters)
            sampler.training,sampler.probability,sampler.seed,sampler.indices = True,0.1,20261104,{'test':0}
            mask,scale = sampler.mask(value.get_value(ttml.autograd.PreferredPrecision.NATIVE),'test')
            cpu_binary = ttnn.to_torch(mask).reshape(1,32,k).float()
            cpu_mask = cpu_binary*scale
            if k == 128 and zero_b:
                repeated,_ = sampler.mask(value.get_value(ttml.autograd.PreferredPrecision.NATIVE),'test')
                assert torch.equal(ttnn.to_torch(repeated).reshape_as(cpu_binary),cpu_binary)
                sampler.seed += 1
                changed,_ = sampler.mask(value.get_value(ttml.autograd.PreferredPrecision.NATIVE),'test')
                assert not torch.equal(ttnn.to_torch(changed).reshape_as(cpu_binary),cpu_binary)
                report['dropout_seed_replay_and_change_passed'] = True
            assert bool(((cpu_mask == 0) | (cpu_mask == torch.tensor(1/0.9,dtype=torch.float32))).all())
            model.lora_dropout['default'] = FixedDropout(cpu_mask)
            with torch.autocast('cpu',dtype=torch.bfloat16):
                expected = model(x)
                expected.backward(seed)
            tensors = []
            for tensor,requires,dtype in [(base.weight,False,ttnn.bfloat16),(a,True,ttnn.float32),(b,True,ttnn.float32)]:
                native = ttml.autograd.Tensor.from_numpy(tensor.detach().float().reshape(1,1,*tensor.shape).numpy(),ttnn.TILE_LAYOUT,dtype)
                native.set_requires_grad(requires)
                tensors.append(native)
            matrix,left,right = tensors
            vector = None
            if bias:
                vector = ttml.autograd.Tensor.from_numpy(base.bias.detach().float().reshape(1,1,1,n).numpy(),ttnn.TILE_LAYOUT,ttnn.bfloat16)
                vector.set_requires_grad(False)
            actual = LoRAProjection.apply(value,matrix,vector,left,right,mask,scale)
            actual.set_grad(ttnn.from_torch(seed.reshape(1,1,32,n),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device))
            actual.backward(False)
            result = {'shape':[32,k,n],'bias':bias,'zero_b':zero_b,
                      'forward':error(torch.from_numpy(actual.to_numpy(ttnn.float32)),expected.detach()),
                      'input_gradient':error(ttnn.to_torch(value.get_grad()),x.grad),
                      'a_gradient':error(ttnn.to_torch(left.get_grad()),a.grad),
                      'b_gradient':error(ttnn.to_torch(right.get_grad()),b.grad)}
            report['projection_cases'].append(result)
            (root/'result.json').write_text(json.dumps(report,indent=2))
            assert all(result[name]['nrmse'] <= 0.01 and result[name]['cosine'] >= 0.9999
                       for name in ['forward','input_gradient','a_gradient','b_gradient']),result
            assert not matrix.is_grad_initialized() and (vector is None or not vector.is_grad_initialized())
            assert left.get_grad().dtype == right.get_grad().dtype == ttnn.float32
            context.reset_graph()
        parameters = ttml.NamedParameters()
        references = {}
        for name,shape,dtype in [('fp32',(1,1,8,128),ttnn.float32),('bf16',(1,1,32,32),ttnn.bfloat16)]:
            tensor = torch.randn(shape)*0.01
            if dtype == ttnn.bfloat16:
                tensor = tensor.bfloat16().float()
            references[name] = tensor.clone().requires_grad_()
            parameters[name] = ttml.autograd.Tensor.from_numpy(tensor.numpy(),ttnn.TILE_LAYOUT,dtype)
            parameters[name].set_requires_grad(True)
        optimizer = ttml.optimizers.AdamWFullPrecision(parameters,
            ttml.optimizers.AdamWFullPrecisionConfig.make(lr=1e-4,beta1=0.9,beta2=0.999,epsilon=1e-8,weight_decay=0.01))
        cpu_optimizer = torch.optim.AdamW(list(references.values()),lr=1e-4,betas=(0.9,0.999),eps=1e-8,weight_decay=0.01)
        report['optimizer_max_abs'] = 0.0
        for step in range(2):
            optimizer.zero_grad()
            for name,p in parameters.items():
                if p.is_grad_initialized():
                    assert p.get_grad().dtype == p.get_value(ttml.autograd.PreferredPrecision.NATIVE).dtype
                gradient = torch.randn_like(references[name])*0.01
                dtype = ttnn.float32 if name == 'fp32' and step == 0 else ttnn.bfloat16
                if dtype == ttnn.bfloat16:
                    gradient = gradient.bfloat16().float()
                references[name].grad = gradient.clone()
                p.set_grad(ttnn.from_torch(gradient,dtype=dtype,layout=ttnn.TILE_LAYOUT,device=device))
            cpu_optimizer.step()
            optimizer.step()
            state = optimizer.get_state_dict()
            for name,p in parameters.items():
                assert p.get_value(ttml.autograd.PreferredPrecision.NATIVE).dtype == (ttnn.float32 if name == 'fp32' else ttnn.bfloat16)
                ref = references[name]
                visible = torch.from_numpy(p.to_numpy(ttnn.float32))
                expected_visible = ref.detach() if name == 'fp32' else ref.detach().bfloat16().float()
                torch.testing.assert_close(visible,expected_visible,atol=2e-6,rtol=5e-4)
                for field,expected in [('master_weights',ref.detach()),('exp_avg',cpu_optimizer.state[ref]['exp_avg']),
                                       ('exp_avg_sq',cpu_optimizer.state[ref]['exp_avg_sq'])]:
                    actual = torch.from_numpy(state[field][name].to_numpy(ttnn.float32))
                    report['optimizer_max_abs'] = max(report['optimizer_max_abs'],(actual-expected).abs().max().item())
                    torch.testing.assert_close(actual,expected,atol=2e-6,rtol=5e-4)
        report['optimizer_steps'] = 2
        report['passed'] = True
    finally:
        context.reset_graph()
        ttml.close_device_mesh()
        report['device_session_seconds'] = time.monotonic()-start
        (root/'result.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
