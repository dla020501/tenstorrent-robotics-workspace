"""Weighted host-stored microbatch gradients: native FP32 sums and AdamW.

CPU tensors are independent test oracles. Actual accumulation, clipping and
updates run on PCI 5. Includes unequal supervised-token counts and resume.
"""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'

import numpy as np
import torch
import ttnn
import ttml
from tenstorrent.offloaded_adamw import OffloadedAdamW
from tenstorrent.lr_schedule import CosineWarmup
from transformers import get_scheduler
from tenstorrent.verify_offloaded_adamw_device import make_parameters
from tenstorrent.verify_fusion_device import device_handles


def main():
    torch.set_num_threads(4);torch.manual_seed(20261107)
    output=Path('/data/s2/minseok/rdt2-assets/evidence/offloaded_accum_device');output.mkdir(exist_ok=True)
    report={'passed':False,'pid':os.getpid(),'scope':__doc__,'restricted_pci_device':5,'steps':[],
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path('tenstorrent/offloaded_adamw.py'),Path('tenstorrent/verify_offloaded_accum_device.py')]}}
    result=output/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        device=context.get_device();report['opened_device_files']=device_handles();assert report['opened_device_files']==[5]
        values={'large.weight':torch.randn(1,1,1024,4096).bfloat16()/16,
                'partial.bias':torch.randn(1,1,33,65).bfloat16(),'fp32.weight':torch.randn(1,1,8,32)}
        parameters=make_parameters(values,device);store=OffloadedAdamW(parameters,lr=1e-4,max_norm=0.1)
        references={name:value.float().clone().requires_grad_() for name,value in values.items()}
        optimizer=torch.optim.AdamW(list(references.values()),lr=1e-4,betas=(0.9,0.999),eps=1e-8,weight_decay=0.01,foreach=False)
        schedule=CosineWarmup(store,1e-4,7,100)
        cpu_schedule=get_scheduler('cosine',optimizer,num_warmup_steps=7,num_training_steps=100)
        for step,weights in enumerate([[29,29],[2,3,5]]):
            store.begin(weights);expected={}
            for micro,weight in enumerate(weights):
                for name,p in parameters.items():
                    raw=torch.randn_like(values[name])/32
                    term=raw.float()*np.float32(weight)
                    expected[name]=expected[name]+term if micro else term
                    p.set_grad(ttnn.from_torch(raw,dtype=ttnn.bfloat16 if raw.dtype==torch.bfloat16 else ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device))
                store.capture('large.');store.capture('partial.');store.finish_backward()
                assert store.micro==micro+1 and all(not p.is_grad_initialized() for p in parameters.values())
            for name in expected:
                expected[name]=expected[name]*np.float32(1.0/sum(weights))
                actual=ttnn.to_torch(store.gradients[name])
                assert actual.dtype==torch.float32
                assert torch.equal(actual.view(torch.uint8),expected[name].view(torch.uint8)),name
            squared=sum(float(value.double().square().sum()) for value in expected.values());norm=squared**0.5
            coefficient=min(1.0,0.1/(norm+1e-6))
            for name,p in references.items():p.grad=expected[name]*coefficient
            lr=store.get_lr();assert lr==float(np.float32(cpu_schedule.get_last_lr()[0]))
            optimizer.step();observed=store.step()
            assert store.get_state_dict()['initial_lr']==float(np.float32(1e-4))
            schedule.step();cpu_schedule.step()
            assert abs(observed/norm-1)<5e-6
            record={'step':step+1,'microbatch_weights':weights,'all_fp32_means_bitwise_exact':True,
                'gradient_norm':observed,'fp64_norm':norm,'optimizer_max_abs':{field:0.0 for field in ['master_weights','exp_avg','exp_avg_sq']}}
            state=store.get_state_dict()
            assert state['lr']==store.get_lr()==float(np.float32(cpu_schedule.get_last_lr()[0]))
            assert state['initial_lr']==store.get_initial_lr()==float(np.float32(1e-4))
            record['learning_rate']=lr;record['next_learning_rate']=store.get_lr()
            for name,p in references.items():
                for field,target in [('master_weights',p.detach()),('exp_avg',optimizer.state[p]['exp_avg']),('exp_avg_sq',optimizer.state[p]['exp_avg_sq'])]:
                    actual=ttnn.to_torch(state[field][name].get_value(ttml.autograd.PreferredPrecision.NATIVE))
                    torch.testing.assert_close(actual,target,atol=2e-7 if field=='master_weights' else 2e-6,rtol=5e-4)
                    record['optimizer_max_abs'][field]=max(record['optimizer_max_abs'][field],float((actual-target).abs().max()))
            report['steps'].append(record);result.write_text(json.dumps(report,indent=2))
            if step==0:
                checkpoint=output/'step1.checkpoint'
                with checkpoint.open('wb') as stream:store.save(stream,{'step':1,'scheduler':schedule.state_dict()})
                parameters=make_parameters(values,device);restored=OffloadedAdamW(parameters,lr=1e-4,max_norm=0.1)
                schedule=CosineWarmup(restored,1e-4,7,100)
                with checkpoint.open('rb') as stream:header=restored.load(stream)
                assert header['step']==1;schedule.load_state_dict(header['scheduler'])
                store=restored
        checkpoint.unlink();report['passed']=True
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
