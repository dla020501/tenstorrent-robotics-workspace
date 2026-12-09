"""One matched OpenRL PPO update (10 full-batch epochs) of the released upper policy and critic."""
import argparse
import hashlib
import json

import numpy as np
import torch
from openrl.algorithms.ppo import PPOAlgorithm
from upper_rollout import ROOT, UPPER, load_checkpoint


def matmul(left,right,device):
    import ttnn
    def tensor(x):
        return ttnn.from_torch(x.detach().contiguous(),device=device,dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT)
    compute=ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4,fp32_dest_acc_en=True,
                                             math_approx_mode=False,packer_l1_acc=True)
    result=ttnn.matmul(tensor(left),tensor(right),compute_kernel_config=compute)
    return ttnn.to_torch(result)


class TTProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,weight,bias,device):
        ctx.save_for_backward(x,weight)
        ctx.device=device
        return matmul(x,weight.T,device)+bias

    @staticmethod
    def backward(ctx,grad):
        x,weight=ctx.saved_tensors
        return ((matmul(grad,weight,ctx.device) if ctx.needs_input_grad[0] else None),
                matmul(grad.T,x,ctx.device),grad.sum(0),None)


class TrainingLinear(torch.nn.Module):
    def __init__(self,linear,device):
        super().__init__()
        self.weight,self.bias=linear.weight,linear.bias
        self.device=device

    def forward(self,x):
        return TTProjection.apply(x,self.weight,self.bias,self.device)


@torch.no_grad()
def prepare_batch(model,files):
    values=[]
    for path in files:
        d=np.load(path)
        obs,ac=torch.tensor(d['obs']),torch.tensor(d['action'])
        n=len(obs)
        mask=torch.ones(n,1)
        prev=model.evaluate_actions(obs,obs,torch.zeros(n,1,64),torch.zeros(n,1,64),ac,mask,None,mask)
        norm=model.models['critic'].value_normalizer
        v=norm.denormalize(prev[0]).flatten()
        last_val=model.get_values(torch.tensor(d['next_obs']),torch.zeros(1,1,64),torch.ones(1,1))
        vnext=0. if bool(d['done']) else float(norm.denormalize(last_val).item())
        gae=0.
        adv=np.empty(n,np.float32)
        for i in reversed(range(n)):
            delta=d['reward'][i]+model.cfg.gamma*vnext-v[i]
            gae=delta+model.cfg.gamma*model.cfg.gae_lambda*gae
            adv[i]=gae
            vnext=v[i]
        ret=torch.from_numpy((adv+v)[:,None])
        values.append((obs,ac,prev[0],ret,prev[1],torch.from_numpy(adv[:,None])))
    obs,ac,v,ret,logp,adv=[torch.cat(xs,dim=0) for xs in zip(*values)]
    adv=(adv-adv.mean())/(adv.std(unbiased=False)+1.e-5)
    n=len(obs)
    return (obs,obs,torch.zeros(n,1,64),torch.zeros(n,1,64),ac,v,ret,torch.ones(n,1),
            torch.ones(n,1),logp,adv,None)


def flat(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters() if p.requires_grad])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('backend',choices=['cpu','tt'])
    ap.add_argument('--data-root',type=type(ROOT),default=ROOT)
    args=ap.parse_args()
    output=args.data_root
    torch.set_num_threads(1)
    mod=load_checkpoint(UPPER)
    files=[output/f'collect_cpu_released_{seed}.npz' for seed in [11,12]]
    sample=prepare_batch(mod,files)
    batch_hash=hashlib.sha256(b''.join(x.numpy().tobytes() for x in sample if x is not None)).hexdigest()
    initial={k:flat(net) for k,net in mod.models.items()}
    optimizer_initial={k:len(o.state) for k,o in mod.optimizers.items()}
    device=None
    if args.backend=='tt':
        import ttnn
        device=ttnn.open_device(device_id=0)
        for net in mod.models.values():
            for name,layer in list(net.named_modules()):
                if isinstance(layer,torch.nn.Linear):
                    net.set_submodule(name,TrainingLinear(layer,device))
    try:
        algo=PPOAlgorithm(mod.cfg,mod,1,'cpu')
        algo.prep_training()
        curve=[]
        for epoch in range(mod.cfg.ppo_epoch):
            v,gn_c,pi,en,gn_a,ratio=algo.ppo_update(sample)
            curve.append(dict(epoch=epoch+1,value_loss=v.item(),actor_loss=pi.item(),entropy=en.item(),
                              actor_grad_norm=gn_a.item(),critic_grad_norm=gn_c.item(),ratio_mean=ratio.mean().item()))
        states={k:dict(net.state_dict()) for k,net in mod.models.items()}
        torch.save(states,output/f'updated_{args.backend}.pt')
        row=dict(sample_sha256=batch_hash,mode=args.backend,policy_params=sum(p.numel() for p in mod.models['policy'].parameters()),
                 critic_params=sum(p.numel() for p in mod.models['critic'].parameters() if p.requires_grad),
                 optimizer=[type(o).__name__ for o in mod.optimizers.values()],optimizer_initial_state_entries=optimizer_initial,
                 optimizer_effective_lr={k:o.param_groups[0]['lr'] for k,o in mod.optimizers.items()},
                 cfg={k:getattr(mod.cfg,k) for k in ['gamma','gae_lambda','lr','critic_lr','clip_param','ppo_epoch','entropy_coef','opti_eps']},
                 transitions=len(sample[0]),delta_l2={k:torch.linalg.vector_norm(flat(net)-initial[k]).item() for k,net in mod.models.items()},
                 curve=curve)
        (output/f'ppo_{args.backend}.json').write_text(json.dumps(row,indent=2)+'\n')
        print(row)
    finally:
        if device is not None: ttnn.close_device(device)


if __name__=='__main__': main()
