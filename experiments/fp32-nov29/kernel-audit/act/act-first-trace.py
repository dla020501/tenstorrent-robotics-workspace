"""Collect the first training forward in a new process, reading held activations in one barrier."""
from importlib.util import spec_from_file_location,module_from_spec
from pathlib import Path
from unittest.mock import patch
import json
import torch
import torch_xla

root=Path(__file__).resolve().parent
spec=spec_from_file_location('act_probe',root/'act-kernel-probe.py')
p=module_from_spec(spec)
spec.loader.exec_module(p)
torch.set_num_threads(4)
torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
batch=torch.load(p.root/'generated/act_train_inputs.pt',weights_only=True)[0]
summary={}
for mode in ('cpu','npu'):
    dev='cpu' if mode=='cpu' else torch_xla.device()
    net=p.configured(p.root/'downloads/act_aloha_sim_transfer_cube_human').to(dev)
    trace=p.register(net)
    with patch('torch.randn_like',side_effect=p.fixed_noise):
        loss,parts=net({k:v.to(dev) for k,v in batch.items()})
    logvar=trace['model.vae_encoder_latent_output_proj'][1].chunk(2,dim=-1)[1]
    exp_logvar=logvar.exp()
    if mode=='npu':
        torch_xla.sync(wait=True)
    summary[mode]={'loss':p.scalar(loss.detach().cpu()),'parts':{k:p.scalar(v) for k,v in parts.items()},
                   'logvar':p.stats(logvar),'exp_logvar':p.stats(exp_logvar),
                   'vae_norms':{k:{'input':p.stats(x),'output':p.stats(y)} for k,(x,y) in trace.items()
                                if k.startswith('model.vae_encoder.layers.')}}
(root/'act-first-trace.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
