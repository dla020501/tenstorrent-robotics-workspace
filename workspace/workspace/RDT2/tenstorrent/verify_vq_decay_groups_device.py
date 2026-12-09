"""Pinned VQ parameter groups, native decay/clipping/AdamW and exact mask resume."""
import hashlib
import json
import os
import time
import unittest
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'

import numpy as np
import torch
import ttnn
import ttml
from tenstorrent.offloaded_adamw import OffloadedAdamW
from tenstorrent.verify_offloaded_adamw_device import make_parameters
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4);torch.manual_seed(20261108)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/vq_decay_groups_device');root.mkdir(exist_ok=True)
    grouping=json.loads(Path('tenstorrent/vq_decay_groups.json').read_text())
    values={'model.layers.0.self_attn.q_proj.weight':torch.ones(1,1,1024,4096).bfloat16(),
            'model.layers.0.self_attn.q_proj.bias':torch.ones(1,1,1,65).bfloat16(),
            'model.layers.0.input_layernorm.weight':torch.ones(1,1,33,65),
            'visual.blocks.0.norm1.weight':torch.ones(1,1,1,65).bfloat16(),
            'model.norm.weight':torch.ones(1,1,1,65).bfloat16()}
    decay=set(values)&set(grouping['decay']);assert len(decay)==3
    report={'passed':False,'pid':os.getpid(),'restricted_pci_device':5,'scope':__doc__,'steps':[],
        'reference_transformers':grouping['reference_transformers'],'full_model_decay_counts':[len(grouping['decay']),len(grouping['no_decay'])],
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path('tenstorrent/offloaded_adamw.py'),Path('tenstorrent/vq_decay_groups.json'),Path(__file__)]}}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        device=context.get_device();report['opened_device_files']=device_handles();assert report['opened_device_files']==[5]
        parameters=make_parameters(values,device)
        native=OffloadedAdamW(parameters,lr=0.02,max_norm=0.1,decay_names=decay)
        reference={name:value.float().clone().requires_grad_() for name,value in values.items()}
        cpu=torch.optim.AdamW([{'params':[reference[name] for name in reference if name in decay],'weight_decay':0.01},
                              {'params':[reference[name] for name in reference if name not in decay],'weight_decay':0.0}],
                              lr=0.02,betas=(0.9,0.999),eps=1e-8,foreach=False)
        for step in range(4):
            weights=[1] if step==0 else [2,3,5]
            native.begin(weights);expected={}
            for micro,weight in enumerate(weights):
                for name,p in parameters.items():
                    raw=torch.zeros_like(values[name]) if step==0 else torch.randn_like(values[name])/32
                    term=raw.float()*np.float32(weight)
                    expected[name]=expected[name]+term if micro else term
                    p.set_grad(ttnn.from_torch(raw,dtype=ttnn.bfloat16 if raw.dtype==torch.bfloat16 else ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device))
                native.finish_backward()
            squared=0.0
            for name in expected:
                expected[name]=expected[name]*np.float32(1.0/sum(weights))
                assert torch.equal(ttnn.to_torch(native.gradients[name]).float().view(torch.int32),expected[name].view(torch.int32)),name
                squared+=float(expected[name].double().square().sum())
            norm=squared**0.5;coefficient=min(1.0,0.1/(norm+1e-6))
            for name,p in reference.items():p.grad=expected[name]*coefficient
            cpu.step();observed=native.step()
            assert abs(observed-norm)<=1e-7+5e-6*norm
            state=native.get_state_dict();record={'step':step+1,'norm':observed,'fp64_norm':norm,
                'optimizer_max_abs':{key:0.0 for key in ['master_weights','exp_avg','exp_avg_sq']}}
            assert state['parameter_weight_decay']==native.weight_decay
            for name,p in reference.items():
                for field,target in [('master_weights',p.detach()),('exp_avg',cpu.state[p]['exp_avg']),('exp_avg_sq',cpu.state[p]['exp_avg_sq'])]:
                    actual=ttnn.to_torch(state[field][name].get_value(ttml.autograd.PreferredPrecision.NATIVE))
                    torch.testing.assert_close(actual,target,atol=3e-6 if field=='master_weights' else 2e-7,rtol=5e-5)
                    record['optimizer_max_abs'][field]=max(record['optimizer_max_abs'][field],float((actual-target).abs().max()))
                visible=ttnn.to_torch(parameters[name].get_value(ttml.autograd.PreferredPrecision.NATIVE))
                master=ttnn.to_torch(state['master_weights'][name].get_value(ttml.autograd.PreferredPrecision.NATIVE))
                assert torch.equal(visible.view(torch.uint8),master.to(visible.dtype).view(torch.uint8)),name
                if step==0:
                    if name in decay:assert bool((master<1.0).all()),name
                    else:assert torch.equal(master,torch.ones_like(master)),name
            report['steps'].append(record);result.write_text(json.dumps(report,indent=2))
            if step==1:
                saved=root/'step2.checkpoint'
                with saved.open('wb') as stream:native.save(stream,{'step':2})
                wrong=OffloadedAdamW(parameters,lr=0.02,max_norm=0.1)
                with saved.open('rb') as stream,unittest.TestCase().assertRaises(AssertionError):wrong.load(stream)
                assert not wrong.optimizers
                report['wrong_decay_policy_rejected_before_restore']=True
                parameters=make_parameters(values,device)
                restored=OffloadedAdamW(parameters,lr=0.02,max_norm=0.1,decay_names=decay)
                with saved.open('rb') as stream:assert restored.load(stream)=={'step':2}
                native=restored
        saved.unlink();report['passed']=True
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
