"""Native RAM-offloaded gradients/AdamW versus resident updates and exact resume."""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'

import torch
import ttnn
import ttml
from tenstorrent.offloaded_adamw import OffloadedAdamW
from tenstorrent.verify_fusion_device import device_handles


def make_parameters(values,device):
    parameters=ttml.NamedParameters()
    for name,value in values.items():
        tensor=ttml.autograd.Tensor.from_numpy(value.float().numpy(),ttnn.TILE_LAYOUT,
            ttnn.bfloat16 if value.dtype==torch.bfloat16 else ttnn.float32)
        tensor.set_requires_grad(True);parameters[name]=tensor
    return parameters


def main():
    torch.set_num_threads(4);torch.manual_seed(20261106)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/offloaded_adamw_device');root.mkdir(exist_ok=True)
    sdk=Path('/workspace/repos/tt-metal/tt-train/sources/ttml/optimizers/adamw_full_precision.cpp')
    report={'passed':False,'pid':os.getpid(),'restricted_pci_device':5,'scope':__doc__,'steps':[],
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path('tenstorrent/offloaded_adamw.py'),Path('tenstorrent/clip_grad.py'),sdk,*Path('tenstorrent/kernels').glob('clip_grad_*.cpp')]}}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    context=ttml.autograd.AutoContext.get_instance();start=time.monotonic();context.open_device([1,1],[0])
    try:
        device=context.get_device();report['opened_device_files']=device_handles();assert report['opened_device_files']==[5]
        values={'a.weight':torch.randn(1,1,33,65).bfloat16(),'a.bias':torch.randn(1,1,1,65).bfloat16(),
                'b.weight':torch.randn(1,1,8,32)}
        baseline=make_parameters(values,device);parameters=make_parameters(values,device)
        resident=ttml.optimizers.AdamWFullPrecision(baseline,
            ttml.optimizers.AdamWFullPrecisionConfig.make(lr=3e-4,beta1=0.9,beta2=0.999,epsilon=1e-8,weight_decay=0.01))
        offload=OffloadedAdamW(parameters,lr=3e-4,max_norm=1e6)
        for step in range(12):
            offload.begin()
            for name,p in parameters.items():
                gradient=torch.randn_like(values[name])/32
                native=ttnn.from_torch(gradient,dtype=ttnn.bfloat16 if gradient.dtype==torch.bfloat16 else ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
                p.set_grad(native);baseline[name].set_grad(ttnn.typecast(native,ttnn.float32))
            offload.capture('a.');offload.capture('b.');offload.finish_backward()
            assert all(not p.is_grad_initialized() for p in parameters.values())
            offload.step();resident.step()
            actual=offload.get_state_dict();expected=resident.get_state_dict()
            assert 'beta1_pow' in actual and 'beta2_pow' in actual
            different=[]
            for name,p in parameters.items():
                a=ttnn.to_torch(p.get_value(ttml.autograd.PreferredPrecision.NATIVE)).contiguous()
                b=ttnn.to_torch(baseline[name].get_value(ttml.autograd.PreferredPrecision.NATIVE)).contiguous()
                if not torch.equal(a.view(torch.uint8),b.view(torch.uint8)):different.append('visible:'+name)
                for field in ['master_weights','exp_avg','exp_avg_sq']:
                    a=ttnn.to_torch(actual[field][name].get_value(ttml.autograd.PreferredPrecision.NATIVE)).contiguous()
                    b=ttnn.to_torch(expected[field][name].get_value(ttml.autograd.PreferredPrecision.NATIVE)).contiguous()
                    if not torch.equal(a.view(torch.uint8),b.view(torch.uint8)):different.append(field+':'+name)
            assert actual['beta1_pow']==expected['beta1_pow'] and actual['beta2_pow']==expected['beta2_pow']
            report['steps'].append({'step':step+1,'different_tensors':different,'beta_powers_exact':True})
            assert not different,report['steps'][-1]
            if step==4:
                checkpoint=root/'step5.checkpoint'
                with checkpoint.open('wb') as stream:offload.save(stream,{'step':5})
                new_parameters=make_parameters(values,device)
                restored=OffloadedAdamW(new_parameters,lr=3e-4,max_norm=1e6)
                with checkpoint.open('rb') as stream:assert restored.load(stream)=={'step':5}
                offload=restored;parameters=new_parameters
                report['checkpoint_bytes']=checkpoint.stat().st_size
            result.write_text(json.dumps(report,indent=2))
        legacy=resident.get_state_dict();legacy.pop('beta1_pow');legacy.pop('beta2_pow')
        old_style=ttml.optimizers.AdamWFullPrecision(baseline,
            ttml.optimizers.AdamWFullPrecisionConfig.make(lr=3e-4,beta1=0.9,beta2=0.999,epsilon=1e-8,weight_decay=0.01))
        old_style.set_state_dict(legacy)
        state=old_style.get_state_dict();expected=resident.get_state_dict()
        report['legacy_pow_recomputation_changes_saved_beta_powers']=any(state[key]!=expected[key] for key in ['beta1_pow','beta2_pow'])
        assert report['legacy_pow_recomputation_changes_saved_beta_powers']
        # A large matrix exercises tile partitions, poisoned padding and active clipping.
        values={'large.weight':torch.randn(1,1,1024,4096).bfloat16()/16,'partial.bias':torch.zeros(1,1,1,65).bfloat16()}
        parameters=make_parameters(values,device);offload=OffloadedAdamW(parameters,lr=1e-4,max_norm=0.1)
        reference={name:value.float().clone().requires_grad_() for name,value in values.items()}
        cpu=torch.optim.AdamW(list(reference.values()),lr=1e-4,betas=(0.9,0.999),eps=1e-8,weight_decay=0.01)
        offload.begin();squared=0.0
        for name,p in parameters.items():
            g=torch.randn_like(values[name]);reference[name].grad=g.float();squared+=float(g.double().square().sum())
            p.set_grad(ttnn.from_torch(g,dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device))
        offload.finish_backward();norm=offload.step();expected_norm=squared**0.5
        assert abs(norm-expected_norm)/expected_norm<5e-6
        coefficient=min(1.0,0.1/(expected_norm+1e-6))
        for p in reference.values():p.grad.mul_(coefficient)
        cpu.step();state=offload.get_state_dict();errors={}
        for name,p in reference.items():
            for field,target in [('master_weights',p.detach()),('exp_avg',cpu.state[p]['exp_avg']),('exp_avg_sq',cpu.state[p]['exp_avg_sq'])]:
                actual=ttnn.to_torch(state[field][name].get_value(ttml.autograd.PreferredPrecision.NATIVE))
                torch.testing.assert_close(actual,target,atol=2e-7 if field=='master_weights' else 2e-6,rtol=5e-4)
                errors[name+':'+field]=float((actual-target).abs().max())
        report['active_clipping']={'norm':norm,'fp64_norm':expected_norm,'optimizer_max_abs':errors}
        report['passed']=True
    finally:
        context.reset_graph();ttml.close_device_mesh();report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
