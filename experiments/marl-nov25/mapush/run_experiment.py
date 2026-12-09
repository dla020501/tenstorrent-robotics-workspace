"""Public 100M MAPush cuboid checkpoint: PPO update, paired CPU/TT actions and simulator crossovers."""
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from mapush_policy import Policy,WEIGHTS
from mapush_sim import MapushEnv
from tt_backend import TTBackend

ROOT=Path(__file__).resolve().parent

def save_json(path, obj):
    tmp=path.with_suffix(".pending")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def weight_sha(p):
    digest=hashlib.sha256()
    for key,val in p.state_dict().items():
        digest.update(key.encode())
        digest.update(val.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()

def moments(layer):
    w=layer.debiasing_term.clamp(min=layer.epsilon)
    mean=layer.running_mean/w
    var=(layer.running_mean_sq/w-mean.square()).clamp(min=.01)
    return mean, var.sqrt()

@torch.no_grad()
def collect(pi, label="cpu"):
    rows=[]
    rng=torch.Generator().manual_seed(381)
    norm=pi.critic.value_normalizer
    mean, std=moments(norm)
    env=MapushEnv()
    for seed in range(700,704):
        o=env.reset(seed)
        seq=[]
        extra_seed=0
        for step in range(200):
            x=torch.from_numpy(o)
            dist=pi.distribution(x)
            a=dist.mean+dist.stddev*torch.randn((2,3),generator=rng)
            logp=dist.log_prob(a)
            v=pi.value(x)
            o,r,done,info=env.step(a.numpy())
            seq.append((x,a,logp,v,torch.from_numpy(r),done))
            if done:
                extra_seed+=1
                o=env.reset(seed+100*extra_seed)
        obs,a,logp,oldv,r,done=zip(*seq)
        oldv=torch.stack(oldv)
        denorm=oldv*std+mean
        v_next=pi.value(torch.from_numpy(o))*std+mean
        adv=torch.empty_like(denorm)
        last_gae=torch.zeros(2)
        for i in reversed(range(200)):
            keep=1-float(done[i])
            delta=r[i]+.99*v_next*keep-denorm[i]
            last_gae=delta+.99*.95*keep*last_gae
            adv[i]=last_gae
            v_next=denorm[i]
        rows.append(dict(obs=torch.stack(obs).flatten(0,1),actions=torch.stack(a).flatten(0,1),
                         old_logp=torch.stack(logp).flatten(0,1),oldv=oldv.flatten(),advantages=adv.flatten(),
                         returns=(adv+denorm).flatten(), rewards=torch.stack(r).flatten(), dones=torch.tensor(done)))
    env.close()
    batch={k:torch.cat([x[k] for x in rows]) for k in rows[0]}
    path=ROOT/"data"/f"rollout_training_{label}.pt"
    torch.save(batch,path)
    return batch

def train(pi,b):
    opts=[torch.optim.Adam(net.parameters(),lr=.0005,eps=.00001) for net in (pi.actor,pi.critic)]
    stats=[]
    norm=pi.critic.value_normalizer
    for epoch in range(10):
        dist=pi.distribution(b["obs"])
        ratio=(dist.log_prob(b["actions"])-b["old_logp"]).exp()
        adv=b["advantages"][:,None]
        policy_loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).sum(1).mean()
        entropy=dist.entropy().sum(1).mean()
        actor_loss=policy_loss-.01*entropy
        val=pi.value(b["obs"])
        old=b["oldv"]
        clipped=old+(val-old).clamp(-.2,.2)
        target=b["returns"]
        beta=norm.beta
        norm.running_mean.mul_(beta).add_(target.mean()*(1.-beta))
        norm.running_mean_sq.mul_(beta).add_(target.square().mean()*(1.-beta))
        norm.debiasing_term.mul_(beta).add_(1.-beta)
        mean,std=moments(norm)
        target=(target-mean)/std
        vl=torch.maximum(F.huber_loss(val,target,reduction='none',delta=10.),
                         F.huber_loss(clipped,target,reduction='none',delta=10.)).mean()
        for opt in opts: opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        (.5*vl).backward()
        ga=torch.nn.utils.clip_grad_norm_(pi.actor.parameters(),10.)
        gv=torch.nn.utils.clip_grad_norm_(pi.critic.parameters(),10.)
        for opt in opts: opt.step()
        stats.append(dict(epoch=epoch+1,actor_loss=float(actor_loss.detach()),value_loss=float(vl.detach()),
                          actor_grad_norm=float(ga),critic_grad_norm=float(gv),entropy=float(entropy.detach())))
    return stats

def metric(a,b):
    a=a.float().reshape(-1); b=b.float().reshape(-1)
    err=(a-b).abs()
    return dict(mae=err.mean().item(),rmse=(err.square().mean().sqrt()).item(),max_abs=err.max().item(),
                cosine=F.cosine_similarity(a,b,dim=0).item(),cpu_mean_abs=a.abs().mean().item())

@torch.no_grad()
def pairs(a,b,obs):
    x,y=a.mean(obs),b.mean(obs)
    cmd=lambda v:(.5*v).clamp(-1,1)*.5
    return dict(observations=len(obs),actor_unclipped=metric(x,y),executed_velocity_command=metric(cmd(x),cmd(y)),
                critic_normalized=metric(a.value(obs),b.value(obs)),executed_diff_over_001=float(((cmd(x)-cmd(y)).abs()>.01).float().mean()),
                cpu_raw_action_abs_percentiles=torch.quantile(x.abs().flatten(),torch.tensor([0.,.5,.95,1.])).tolist())

@torch.no_grad()
def rollout(pi, trainer, evaluator, seeds=range(8), env=None, folder="trajectories"):
    env=MapushEnv() if env is None else env
    out=[]
    for seed in seeds:
        path=ROOT/folder/f"{trainer}-{evaluator}-s{seed}.npz"
        report=path.with_suffix(".json")
        if report.exists():
            out.append(json.loads(report.read_text()))
            continue
        start=time.monotonic()
        ob=env.reset(seed)
        initial=env.init_hash()
        start_dist=env.distance()
        qhist=[env.data.qpos.copy()]
        ohist=[]; ahist=[]; rhist=[]; dhist=[start_dist]
        for step in range(1000):
            a=pi.mean(torch.from_numpy(ob)).numpy()
            ohist.append(ob); ahist.append(a)
            ob,r,d,info=env.step(a)
            qhist.append(env.data.qpos.copy()); rhist.append(r); dhist.append(info["distance_m"])
            if d: break
        np.savez_compressed(path,qpos=qhist,observations=ohist,actions=ahist,rewards=rhist,distance=dhist,goal=env.goal,friction=env.friction)
        row=dict(trained_on=trainer,evaluated_on=evaluator,seed=seed,initial_sha256=initial,initial_distance_m=start_dist,
                 minimum_distance_m=min(dhist),box_displacement_m=float(np.linalg.norm(qhist[-1][env.root_q[2]:env.root_q[2]+2])),
                 team_return=float(np.mean(np.sum(rhist,axis=0))),**info, trajectory=str(path.relative_to(ROOT)),
                 trajectory_sha256=sha(path),video=str(Path('videos')/(path.stem+'.mp4')),wall_seconds=time.monotonic()-start)
        out.append(row)
        save_json(report,row)
        print(trainer,evaluator,seed,info,flush=True)
    env.close()
    return out

def main():
    torch.set_num_threads(1)
    torch.manual_seed(381)
    p=Policy()
    initial_sha=weight_sha(p)
    batch=collect(p)
    cpu_train=train(p,batch)
    torch.save(p.state_dict(),ROOT/'data/cpu-trained.pt')
    save_json(ROOT/'data/cpu-training.json',cpu_train)
    summaries=[]
    original=Policy()
    summaries+=rollout(original,"original","cpu")
    summaries+=rollout(p,"cpu","cpu")
    b=TTBackend(0)
    try:
        n=Policy(backend=b)
        assert initial_sha==weight_sha(n)
        pre=pairs(original,n,batch["obs"])
        summaries+=rollout(n,"original","tt")
        prior=dict(b.counts)
        tt_train=train(n,batch)
        train_calls={k:v-prior.get(k,0) for k,v in b.counts.items()}
        torch.save(n.state_dict(),ROOT/'data/tt-trained.pt')
        post_ref=Policy()
        post_ref.load_state_dict(n.state_dict())
        save_json(ROOT/'data/tt-training.json',tt_train)
        post=pairs(post_ref,n,batch["obs"])
        disagreement=pairs(p,post_ref,batch["obs"])
        summaries+=rollout(post_ref,"tt","cpu")
        summaries+=rollout(n,"tt","tt")
        cpu_on_tt=Policy(backend=b)
        cpu_on_tt.load_state_dict(p.state_dict())
        cpu_post=pairs(p,cpu_on_tt,batch["obs"])
        summaries+=rollout(cpu_on_tt,"cpu","tt")
        weight_diff=metric(torch.cat([x.flatten() for x in p.parameters()]),torch.cat([x.flatten() for x in n.parameters()]))
        out=dict(upstream="https://github.com/collaborative-mapush/MAPush",commit="0e61e1bac03ed42300b48bb988d4a5b87cdee13b",
                 checkpoint=str(WEIGHTS.relative_to(WEIGHTS.parents[4])),checkpoint_sha256=sha(WEIGHTS),
                 start_parameter_sha256=initial_sha,cpu_trained_parameter_sha256=weight_sha(p),tt_trained_parameter_sha256=weight_sha(n),
                 trainable_parameters=sum(x.numel() for x in n.parameters() if x.requires_grad),model="cuboid mid-level actor and critic",
                 training=dict(algorithm="PPO, fixed on-policy batch from original CPU checkpoint",physical_steps=800,agents=2,
                     observations=len(batch["obs"]),dataset_sha256=sha(ROOT/'data/rollout_training_cpu.pt'),reset_seeds=list(range(700,704)),
                     epochs=10, lr=.0005, gamma=.99,gae_lambda=.95,epsilon=.00001,clip=.2,fresh_adam=True,normalize_advantages=False,
                     frozen_locomotion="CPU author adaptation/body/actuator TorchScript",cpu=cpu_train,tt=tt_train,tt_matmul_calls=train_calls),
                 same_weight=dict(original=pre,trained_cpu=cpu_post,trained_tt=post),matched_training_difference_cpu_evaluation=disagreement,
                 trained_parameter_difference=weight_diff,tt_statistics=b.statistics(),episodes=summaries,
                 success_rule="cuboid center to target center XY Euclidean distance <1.0 m within 1000 × 0.02 s",
                 execution="TTNN FP32 HiFi4 forward and backward MLP matmuls. CPU normalization/ReLU/bias, PPO loss, Adam, low-level controller and MuJoCo.")
        save_json(ROOT/"experiment.json",out)
    finally: b.close()

if __name__=="__main__":main()
