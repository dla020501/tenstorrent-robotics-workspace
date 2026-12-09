"""CPU-only FM gradient diagnosis at recorded native forward boundaries.

Transparent-value replacements preserve CPU derivatives while changing their
evaluation points. These diagnostic graphs are not training/inference paths
and never waive the original unmodified CPU Flash gates.
"""
import hashlib
import json
from functools import partial
from pathlib import Path
from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from models.rdt_runner import RDTRunner


class NativeValue(torch.autograd.Function):
    @staticmethod
    def forward(ctx,original,value):return value.reshape_as(original).to(original.dtype).clone()

    @staticmethod
    def backward(ctx,dy):return dy,None


def capture_start(trace,module,args):
    trace['input_tokens']=args[0].detach().clone()
    trace['condition']=args[1].detach().clone()


def pin_start(native,first,module,args):
    values=list(args)
    if first:values[0]=NativeValue.apply(values[0],native['input_tokens'][:,:,:28].reshape(1,28,1024))
    values[1]=NativeValue.apply(values[1],native['timestep_condition'])
    return tuple(values)


def pin_output(native,name,module,args,output):
    value=native[name].reshape(1,32,1024)[:,:28]
    return NativeValue.apply(output,value)


def pin_final(native,module,args,output):
    value=torch.cat([native['prediction'].reshape(1,24,20).to(output.dtype),output.detach()[:,24:]],dim=1)
    return NativeValue.apply(output,value)


def error(actual,expected):
    a,b=actual.double().flatten(),expected.double().flatten()
    return {'nrmse':float((a-b).norm()/b.norm().clamp_min(1e-30)),
        'cosine':float((a@b)/(a.norm()*b.norm()).clamp_min(1e-30)),
        'max_abs':float((a-b).abs().max())}


def main():
    torch.set_num_threads(4)
    root=Path('/data/s2/minseok/rdt2-assets/evidence/fm_resident_expert_training')
    inputs=torch.load(root/'cpu_evidence.pt',weights_only=True,map_location='cpu')
    observed=torch.load(root/'device_evidence.pt',weights_only=True,map_location='cpu')
    gradients=torch.load(root/'gradients.pt',weights_only=True,mmap=True,map_location='cpu')
    source=Path('outputs/tenstorrent/checkpoint');cfg=json.loads((source/'source.json').read_text())['config']
    weights=torch.load((source/'weights_path.txt').read_text(),weights_only=True,mmap=True,map_location='cpu')
    model=RDTRunner(cfg['action_dim'],cfg['pred_horizon'],
        {k:cfg[k] for k in ['rdt','act_adaptor','state_adaptor','noise_scheduler']},cfg['act_pos_emb_config'],
        state_dim=cfg['state_dim'],dtype=torch.bfloat16)
    model.load_state_dict({name:value.bfloat16() for name,value in weights.items()},strict=True,assign=True)
    native=observed['actual_trace'];start={}
    time=inputs['timestep'].reshape(1,1,1)
    noisy=(inputs['actions']*time+inputs['noise']*(1-time)).bfloat16()
    hook=model.model.blocks[0].register_forward_pre_hook(partial(capture_start,start))
    with torch.no_grad(),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        baseline=model.predict_velocity(None,inputs['cache'],inputs['mask'],None,inputs['state'],noisy,inputs['timestep'])
    hook.remove();assert torch.equal(baseline,inputs['expected_forward'])
    start_errors={name:error(value,native[key][:,:,:28].reshape_as(value) if name=='input_tokens' else native[key].reshape_as(value))
        for name,key,value in [('input_tokens','input_tokens',start['input_tokens']),('condition','timestep_condition',start['condition'])]}
    output=Path('/data/s2/minseok/rdt2-assets/evidence/fm_native_point_audit');output.mkdir(exist_ok=True)
    report={'audit_completed':False,'npu_executions':0,'scope':__doc__,'original_cpu_gradient_gates_waived':False,
        'unmodified_flash_forward_exact':True,'initial_values':start_errors,'cases':[],
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),Path('models/rdt/model.py'),Path('models/rdt/blocks.py'),Path('models/rdt/attention.py'),Path('models/rdt_runner.py')]}}
    result=output/'result.json';result.write_text(json.dumps(report,indent=2))
    modes=[('flash_original',SDPBackend.FLASH_ATTENTION,False,False),('math_original',SDPBackend.MATH,False,False)]
    if any(e['max_abs'] for e in start_errors.values()):
        modes += [('flash_native_start',SDPBackend.FLASH_ATTENTION,True,False),('math_native_start',SDPBackend.MATH,True,False)]
    modes += [('math_native_boundaries',SDPBackend.MATH,True,True),('flash_native_boundaries',SDPBackend.FLASH_ATTENTION,True,True)]
    selected={};failed=json.loads((root/'result.json').read_text())['gradient_gate_failures']
    for label,backend,pin_initial,pin_blocks in modes:
        hooks=[];model.zero_grad(set_to_none=True)
        if pin_initial:
            for layer,block in enumerate(model.model.blocks):hooks.append(block.register_forward_pre_hook(partial(pin_start,native,layer==0)))
            hooks.append(model.model.final_layer.register_forward_pre_hook(partial(pin_start,native,False)))
        if pin_blocks:
            for layer,block in enumerate(model.model.blocks):hooks.append(block.register_forward_hook(partial(pin_output,native,f'block_{layer}')))
            hooks.append(model.model.final_layer.register_forward_hook(partial(pin_final,native)))
        with sdpa_kernel(backend):
            prediction=model.predict_velocity(None,inputs['cache'],inputs['mask'],None,inputs['state'],noisy,inputs['timestep'])
            loss=torch.nn.functional.mse_loss(prediction.float(),(inputs['actions']-inputs['noise']).float());loss.backward()
        for hook in hooks:hook.remove()
        actual={name:p.grad for name,p in model.named_parameters() if p.grad is not None}
        assert actual.keys()==gradients['actual'].keys()
        if label=='flash_original':assert all(torch.equal(value.float(),gradients['expected'][name].float()) for name,value in actual.items())
        errors={name:error(gradients['actual'][name],value) for name,value in actual.items()}
        failures=[name for name,e in errors.items() if e['nrmse']>0.08 or e['cosine']<0.995]
        report['cases'].append({'name':label,'diagnostic_pinned_forward':pin_initial or pin_blocks,'loss':float(loss.detach()),
            'forward_vs_native':error(observed['actual_forward'],prediction.detach()),'failed_8_percent_diagnostic_gates':failures,
            'gradient_errors':errors})
        selected[label]={name:actual[name].detach().clone() for name in failed}
        result.write_text(json.dumps(report,indent=2));print(label,len(failures),{name:errors[name]['nrmse'] for name in failed},flush=True)
    torch.save(selected,output/'selected_gradients.pt')
    report['audit_completed']=True;result.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
