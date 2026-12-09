"""CPU-only diagnosis at saved native VQ loss/final-norm boundaries.

These substituted evaluation points diagnose local arithmetic and propagated
error; they cannot qualify the independent original whole-model gradients.
"""
import hashlib
import json
from pathlib import Path
from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
from safetensors import safe_open
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLRMSNorm


def error(actual,expected):
    a,b=actual.detach().double().flatten(),expected.detach().double().flatten()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    return {'nrmse':float((a-b).norm()/b.norm().clamp_min(1e-30)),
        'cosine':float((a@b)/(a.norm()*b.norm()).clamp_min(1e-30))}


def main(microbatches=2):
    assert microbatches in (1,2)
    torch.set_num_threads(4)
    assets=Path('/data/s2/minseok/rdt2-assets');root=assets/'evidence/vq_global_mixed_device_pre_ce_fp32'
    original=torch.load(assets/'evidence/vq_global_mixed_reference/evidence.pt',weights_only=True,mmap=True)
    index=json.loads((assets/'rdt2_vq/model.safetensors.index.json').read_text())['weight_map']
    weights={}
    for name in ['lm_head.weight','model.norm.weight']:
        with safe_open(assets/'rdt2_vq'/index[name],framework='pt',device='cpu') as stream:
            weights[name]=stream.get_tensor(name)
    report={'scope':__doc__,'npu_executions':0,'original_cpu_gradient_gates_waived':False,'microbatches':[],
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    accumulated=None;corrected_accumulated=None
    for micro in range(microbatches):
        data=torch.load(root/f'boundaries_{micro}.pt',weights_only=True,mmap=True)
        raw=original['raw_inputs'][micro];targets=raw['labels'][0,1:]
        selected=(targets!=-100).nonzero().flatten();targets=targets[selected]
        logits=data['logits'].detach().requires_grad_()
        loss=torch.nn.functional.cross_entropy(logits.float(),targets);loss.backward()
        native_logit_gradient=data['logit_gradient'].reshape(-1,logits.shape[-1])[:len(targets)]
        native_hidden_gradient=data['hidden_gradient'].reshape(-1,3584)[selected]
        # Same native logits, original CPU CE; then separately pin only its
        # adjoint to separate CE seed error from projection backward error.
        cpu_hidden=logits.grad@weights['lm_head.weight']
        pinned_hidden=native_logit_gradient@weights['lm_head.weight']
        x=data['final_norm_input'].detach().requires_grad_()
        norm=Qwen2_5_VLRMSNorm(3584,eps=1e-6).bfloat16()
        norm.weight.data.copy_(weights['model.norm.weight'])
        y=norm(x);y.backward(data['hidden_gradient'])
        local=norm.weight.grad.float()*0.5
        accumulated=local if accumulated is None else accumulated+local
        record={'key':original['keys'][micro],
            'ce_logit_vjp_at_native_logits':error(native_logit_gradient,logits.grad),
            'lm_head_vjp_original_ce_at_native_logits':error(native_hidden_gradient,cpu_hidden),
            'lm_head_vjp_at_native_logit_adjoint':error(native_hidden_gradient,pinned_hidden),
            'final_norm_forward_at_native_input':error(data['hidden'],y.reshape(-1,3584)[:data['hidden'].shape[0]]),
            'final_norm_input_vjp_at_native_input_and_adjoint':error(data['final_norm_input_gradient'],x.grad)}
        norm.zero_grad(set_to_none=True);x.grad=None
        corrected=torch.zeros_like(data['hidden_gradient'])
        corrected.reshape(-1,3584)[selected]=cpu_hidden
        norm(x).backward(corrected)
        corrected_local=norm.weight.grad.float()*0.5
        record['norm_weight_effect_of_cpu_ce_seed']=error(local,corrected_local)
        corrected_accumulated=corrected_local if corrected_accumulated is None else corrected_accumulated+corrected_local
        report['microbatches'].append(record)
        (root/'loss_norm_boundary_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    if microbatches==2:
        report['pinned_point_norm_weight_vs_independent_original']=error(accumulated,original['gradients']['model.norm.weight'])
        report['cpu_ce_seed_at_native_forward_point_norm_weight_vs_independent_original']=error(corrected_accumulated,original['gradients']['model.norm.weight'])
    report['audit_completed']=microbatches==2
    (root/'loss_norm_boundary_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
