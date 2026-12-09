"""Replay the first ACT training batch, then isolate LayerNorm using identical activations."""
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import math
import os
import sys

import pydantic
import torch
import torch_xla
from torch_xla.core import xla_model as xm

root = Path('/data/s2/minseok/vla7')
out = Path(__file__).resolve().parent
sys.path[:0] = [str(root / p) for p in ('src/lerobot033/src', 'smolvision', 'robotpy', 'py')]
sys.path.extend(['/workspace/workspace/.venv/lib/python3.12/site-packages',
                 '/data/s2/minseok/vla-jepa/bundle-runtime/opt/tt-venv/lib/python3.12/site-packages'])
sys.path.insert(0, '/data/s2/minseok/fp32-nov29/tasks')
from act_norm import VectorNorm
from lerobot.configs.types import PolicyFeature, FeatureType, NormalizationMode
from lerobot.policies.act.modeling_act import ACTConfig, ACTPolicy
from safetensors.torch import load_file

def scalar(x):
    value = float(x)
    return value if math.isfinite(value) else str(value)

def stats(t):
    t = t.detach().cpu()
    finite = t[t.isfinite()]
    return dict(shape=list(t.shape), nonfinite=int(t.numel()-finite.numel()),
                finite_min=scalar(finite.min()) if finite.numel() else None,
                finite_max=scalar(finite.max()) if finite.numel() else None)

def errors(x, ref):
    delta = (x.detach().cpu().double()-ref.detach().cpu().double()).abs()
    mask = delta.isfinite()
    return dict(finite_pairs=int(mask.sum()), mae=scalar(delta[mask].mean()) if mask.any() else None,
                maximum=scalar(delta[mask].max()) if mask.any() else None)

def fixed_noise(x,*args,**kwargs):
    return torch.randn(tuple(x.shape), dtype=x.dtype, generator=torch.Generator().manual_seed(310)).to(x.device)

def configured(ckpt):
    cfg = json.loads((ckpt/'config.json').read_text())
    cfg.pop('type')
    cfg.update(device='cpu',pretrained_backbone_weights=None)
    for k in ('input_features','output_features'):
        cfg[k] = {j:PolicyFeature(FeatureType(v['type']),tuple(v['shape'])) for j,v in cfg[k].items()}
    cfg['normalization_mapping'] = {k:NormalizationMode(v) for k,v in cfg['normalization_mapping'].items()}
    m = ACTPolicy(ACTConfig(**cfg))
    m.load_state_dict(load_file(ckpt/'model.safetensors'))
    m.train()
    for layer in m.modules():
        if isinstance(layer,(torch.nn.Dropout,torch.nn.modules.batchnorm._BatchNorm)):
            layer.eval()
        if isinstance(layer,torch.nn.MultiheadAttention):
            layer.dropout=0.
    return m

def register(m):
    captured = {}
    def hook(name):
        def collect(module,args,result):
            captured[name] = (args[0].detach(),result.detach())
        return collect
    for name,layer in m.named_modules():
        if isinstance(layer,torch.nn.LayerNorm) or name in ('model.vae_encoder_latent_output_proj','model.action_head'):
            layer.register_forward_hook(hook(name))
    return captured

def save(report):
    (out/'act-kernel-result.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    
def main():
    torch.set_num_threads(4)
    options = {'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'}
    torch_xla.set_custom_compile_options(options)
    ckpt = root/'downloads/act_aloha_sim_transfer_cube_human'
    batchfile = root/'generated/act_train_inputs.pt'
    batch = torch.load(batchfile,weights_only=True)[0]
    check = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    report = dict(chip=os.environ['TT_VISIBLE_DEVICES'],torch=torch.__version__,torch_xla=version('torch-xla'),
                  pjrt=version('pjrt-plugin-tt'),compile=options, checkpoint_sha256=check(ckpt/'model.safetensors'),
                  batches_sha256=check(batchfile),batch_index=0,posterior_noise_seed=310,train_steps=0,
                  precision='FP32 tensors; native matrix path TF32-capable', variants={}, instrumented={}, isolated={})
    dev = torch_xla.device()
    for mode in ('cpu','native','vae_only','downstream_only','all'):
        m=configured(ckpt)
        for name,layer in list(m.named_modules()):
            if isinstance(layer,torch.nn.LayerNorm) and (mode=='all' or
                  mode=='vae_only' and name.startswith('model.vae_encoder.') or
                  mode=='downstream_only' and not name.startswith('model.vae_encoder.')):
                m.set_submodule(name,VectorNorm(layer))
        device='cpu' if mode=='cpu' else dev
        m.to(device)
        with patch('torch.randn_like',side_effect=fixed_noise):
            loss,parts=m({k:v.to(device) for k,v in batch.items()})
        report['variants'][mode]={k:scalar(v) for k,v in parts.items()} | {'total':scalar(loss.detach().cpu())}
        save(report)
        print(mode,report['variants'][mode],flush=True)
        del loss,m
    cpu_inputs={}
    for mode,device in [('cpu','cpu'),('native',dev)]:
        m=configured(ckpt).to(device)
        acts=register(m)
        with patch('torch.randn_like',side_effect=fixed_noise):
            loss,parts=m({k:v.to(device) for k,v in batch.items()})
        rows={}
        for name,(x,y) in acts.items():
            x,y=x.cpu(),y.cpu()
            rows[name]={'in':stats(x),'out':stats(y)}
            if name=='model.vae_encoder_latent_output_proj':
                mu,logvar=y.chunk(2,dim=-1)
                rows[name].update(mu=stats(mu),logvar=stats(logvar),host_exp_logvar=stats(logvar.exp()))
            if mode=='cpu':
                cpu_inputs[name]=x
        report['instrumented'][mode]={'layers':rows,'loss':scalar(loss.detach().cpu()),'parts':{k:scalar(v) for k,v in parts.items()}}
        save(report)
        del loss,m,acts
    m=configured(ckpt)
    for name,x in cpu_inputs.items():
        layer=m.get_submodule(name)
        if not isinstance(layer,torch.nn.LayerNorm):
            continue
        ref=layer(x).detach()
        xx=x.to(dev)
        w,b=layer.weight.detach().to(dev),layer.bias.detach().to(dev)
        native,mean,rstd=torch.native_layer_norm(xx,layer.normalized_shape,w,b,layer.eps)
        if not report['isolated']:
            (out/'act-layernorm.mlir').write_text(xm.get_stablehlo([native,mean,rstd]))
        reference_mean=x.mean(-1,keepdim=True)
        reference_rstd=(x.var(-1,unbiased=False,keepdim=True)+layer.eps).rsqrt()
        vector=VectorNorm(layer).to(dev)(xx)
        row=dict(shape=list(x.shape),dtype=str(xx.dtype),source='CPU activation, same FP32 values fed to both devices',
                 native=errors(native,ref),vector=errors(vector,ref),mean=errors(mean,reference_mean),rstd=errors(rstd,reference_rstd))
        row['native_stats']=stats(native)
        report['isolated'][name]=row
        save(report)
    print('isolated',len(report['isolated']),flush=True)

if __name__=='__main__':
    main()
