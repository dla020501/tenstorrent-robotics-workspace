"""Verify Adam against a CPU update supplied with the exact gradient produced by the NPU."""
import hashlib
import json
from pathlib import Path
import torch
from resident_ppo import unflatten

root=Path(__file__).resolve().parent
def digest(x):return hashlib.sha256(x.detach().contiguous().numpy().tobytes()).hexdigest()
def distance(x,y):
    delta=x-y
    return dict(mae=delta.abs().mean().item(),max_abs=delta.abs().max().item(),l2=delta.norm().item())
def main():
    b=torch.load(root/'input.pt',weights_only=True)
    historical=torch.load(root/'native_upper/old_hybrid.pt',weights_only=True)
    out={'training_batch_sha256':b['sample_sha256'],'networks':{}}
    for k in ['policy','critic']:
        init=b[k]
        x=torch.load(root/f'xla_primitive_{k}_epoch1.pt',weights_only=True)
        final=torch.load(root/f'xla_primitive_{k}_epoch10.pt',weights_only=True)
        gold=torch.load(root/f'cpu_primitive_{k}_epoch10.pt',weights_only=True)
        ref1=torch.load(root/f'cpu_primitive_{k}_epoch1.pt',weights_only=True)
        # This verification feeds the actual NPU gradient to official torch.optim.Adam.
        w=torch.nn.Parameter(init['weights'].clone())
        opt=torch.optim.Adam([w],**{q:init['adam'][q] for q in ['betas','eps','lr','weight_decay','amsgrad']},foreach=False)
        opt.state[w]={'step':torch.tensor(init['steps'][0]),'exp_avg':init['first'].clone(),'exp_avg_sq':init['second'].clone()}
        w.grad=x['clipped_grad'].clone()
        opt.step()
        same={'weights':distance(x['weights'],w.detach()),'first':distance(x['first'],opt.state[w]['exp_avg']),
              'second':distance(x['second'],opt.state[w]['exp_avg_sq'])}
        by_param={}
        for i,name in enumerate(init['names']):
            idx=sum(q.numel() for q in init['shapes'][:i]); count=init['shapes'][i].numel()
            sl=slice(idx,idx+count)
            by_param[name]=dict(shape=list(init['shapes'][i]),finite=all(torch.isfinite(final[j][sl]).all().item() for j in ('weights','first','second','raw_grad','clipped_grad')),
                    grad_l2=float(final['raw_grad'][sl].norm()),
                    delta_l2={j:float((init[j][sl]-final[j][sl]).norm()) for j in ['weights','first','second']})
        hybrid=torch.cat([historical[k][q].reshape(-1) for q in init['names']])
        out['networks'][k]=dict(first_update_same_clipped_gradient_cpu_adam=same,
               first_update_gradient_difference_cpu_vs_xla=distance(ref1['clipped_grad'],x['clipped_grad']),
               final_trained_weights_cpu_vs_xla=distance(final['weights'],gold['weights']),
               final_hybrid_vs_xla=distance(final['weights'],hybrid),initial_state_tensor_sha256={j:digest(init[j]) for j in ('weights','first','second')},
               final_state_tensor_sha256={j:digest(final[j]) for j in ('weights','first','second','raw_grad','clipped_grad')},
               parameters=by_param)
    (root/'optimizer_audit.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print({k:a['first_update_same_clipped_gradient_cpu_adam'] for k,a in out['networks'].items()})
if __name__=='__main__':main()
