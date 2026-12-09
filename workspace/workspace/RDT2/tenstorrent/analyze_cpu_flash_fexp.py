"""CPU-only pinned AVX512 Flash exponential audit, never a native fallback.

Uses fexp_u20's exact constants/FMA boundaries on each complete 16-lane row
vector, and accurate exponentials for scalar tails/backward reconstruction.
The original 250 gradient gates remain unchanged.
"""
import hashlib
import json
from pathlib import Path
from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
from models.rdt_runner import RDTRunner
from tenstorrent.analyze_flash_rounding import FlashRounding


def fma(a,b,c):
    return (a.double()*b+c.double()).float()


def fexp_u20(x):
    log2e=torch.tensor(0x3fb8aa3b,dtype=torch.int32).view(torch.float32)
    src=x*log2e;fraction=src-src.floor()
    p=fma(fraction,torch.tensor(-0.079204240219773236,dtype=torch.float32),torch.tensor(-0.22433836478672356,dtype=torch.float32))
    p=fma(fraction,p,torch.tensor(0.30354260500649682,dtype=torch.float32))
    p=fma(fraction,p,torch.tensor(0.00010703434948458272,dtype=torch.float32))
    result=fma(torch.tensor(8388608.0),src-p,torch.tensor(1065353216.0)).to(torch.int32).view(torch.float32)
    lower=torch.tensor(-1028740016,dtype=torch.int32).view(torch.float32)
    upper=torch.tensor(0x42b17218,dtype=torch.int32).view(torch.float32)
    return torch.where(x<lower,0.0,torch.where(x>upper,float('inf'),result))


class PinnedFlash(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,mask,scale):
        scores=(q.float()@k.float().transpose(-1,-2))*scale
        if mask is not None:scores=scores.masked_fill(~mask,-float('inf')) if mask.dtype==torch.bool else scores+mask
        maximum=scores.amax(-1,keepdim=True);maximum=torch.where(torch.isfinite(maximum),maximum,0)
        centered=scores-maximum
        count=16*(scores.shape[-1]//16)
        exponential=torch.cat([fexp_u20(centered[...,:count]),centered[...,count:].exp()],dim=-1)
        denominator=exponential.sum(-1,keepdim=True).clamp_min(1e-30)
        out=((exponential.to(q.dtype).float()@v.float())/denominator).to(q.dtype)
        probability=(scores-(maximum+denominator.log())).exp()
        ctx.save_for_backward(q,k,v,out,probability);ctx.scale=scale
        return out

    @staticmethod
    def backward(ctx,dy):
        return FlashRounding.backward(ctx,dy)


def pinned_sdpa(query,key,value,attn_mask=None,dropout_p=0.0,is_causal=False,scale=None,enable_gqa=False):
    assert dropout_p==0 and not is_causal and not enable_gqa
    return PinnedFlash.apply(query,key,value,attn_mask,query.shape[-1]**-0.5 if scale is None else scale)


def main():
    torch.set_num_threads(4)
    root=Path('outputs/tenstorrent/fm_device')
    inputs=torch.load(root/'cpu_evidence.pt',weights_only=True,map_location='cpu')
    expected=torch.load(root/'gradients.pt',weights_only=True,mmap=True,map_location='cpu')['expected']
    source=Path('outputs/tenstorrent/checkpoint');cfg=json.loads((source/'source.json').read_text())['config']
    weights=torch.load((source/'weights_path.txt').read_text(),weights_only=True,mmap=True,map_location='cpu')
    model=RDTRunner(cfg['action_dim'],cfg['pred_horizon'],
        {key:cfg[key] for key in ['rdt','act_adaptor','state_adaptor','noise_scheduler']},
        cfg['act_pos_emb_config'],state_dim=cfg['state_dim'],dtype=torch.bfloat16)
    model.load_state_dict({name:value.bfloat16() for name,value in weights.items()},strict=True,assign=True)
    original=torch.nn.functional.scaled_dot_product_attention
    torch.nn.functional.scaled_dot_product_attention=pinned_sdpa
    t=inputs['timestep'].reshape(1,1,1)
    noisy=(inputs['actions']*t+inputs['noise']*(1-t)).bfloat16()
    prediction=model.predict_velocity(None,inputs['cache'],inputs['mask'],None,inputs['state'],noisy,inputs['timestep'])
    loss=torch.nn.functional.mse_loss(prediction.float(),(inputs['actions']-inputs['noise']).float());loss.backward()
    torch.nn.functional.scaled_dot_product_attention=original
    actual={name:p.grad.detach() for name,p in model.named_parameters() if p.grad is not None};assert actual.keys()==expected.keys()
    errors={}
    for name,value in actual.items():
        a,b=value.double().flatten(),expected[name].double().flatten()
        errors[name]={'nrmse':float((a-b).norm()/b.norm().clamp_min(1e-30)),
            'cosine':float((a@b)/(a.norm()*b.norm()).clamp_min(1e-30))}
    failures=[name for name,e in errors.items() if e['nrmse']>0.08 or e['cosine']<0.995]
    header=Path('/opt/venvs/metal/lib/python3.12/site-packages/torch/include/ATen/cpu/vec/vec512/vec512_float.h')
    output=Path('/data/s2/minseok/rdt2-assets/evidence/cpu_flash_fexp_audit');output.mkdir(exist_ok=True)
    report={'audit_completed':True,'npu_executions':0,'torch_commit':torch.version.git_version,
        'scope':__doc__,'original_gradient_gates_passed':not failures,'failures':failures,'gradient_errors':errors,
        'forward_nrmse':float((prediction.float()-inputs['expected_forward'].float()).norm()/inputs['expected_forward'].float().norm()),
        'loss':float(loss),'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),header]}}
    torch.save({'actual':actual,'prediction':prediction.detach()},output/'evidence.pt')
    (output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='gradient_errors'},indent=2))
    print(json.dumps({name:errors[name] for name in failures},indent=2))


if __name__=='__main__':main()
