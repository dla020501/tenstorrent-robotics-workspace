"""On-policy native PhysX collection with the initial actor/critic and GAE on TT, followed by resident PPO."""
import math
import torch
from resident_ppo import ROOT,Engine,setup,cpu,save
from native_client import NativeBatch
from run_experiment import moments

@torch.no_grad()
def collect():
    e=Engine('xla'); pi=setup(e)
    env=NativeBatch(701,4,'online-xla')
    generator=torch.Generator().manual_seed(381)
    mean,std=moments(pi.critic.value_normalizer)
    x=torch.from_numpy(env.initial['obs']).reshape(-1,8).to(e.device)
    records=[]
    for step in range(200):
        mu=pi.mean(x);v=pi.value(x)
        logstd=pi.actor.act.action_out.logstd._bias.reshape(1,3)
        eps=torch.randn((8,3),generator=generator).to(e.device)
        a=mu+eps*logstd.exp()
        logp=-.5*(a-mu).square()*(-2*logstd).exp()-logstd-.5*math.log(2*math.pi)
        e.sync()
        state=env.step(cpu(a).numpy())
        records.append((x,a,logp,v,torch.from_numpy(state['reward']).flatten().to(e.device),
            torch.from_numpy(state['done']).bool().repeat_interleave(2).to(e.device)))
        x=torch.from_numpy(state['obs']).reshape(-1,8).to(e.device)
    env.close()
    nv=pi.value(x)*std+mean
    xs,aa,logp,oldv,rr,dd=map(torch.stack,zip(*records))
    v=oldv*std+mean;gae=torch.zeros_like(nv)
    adv=[]
    for t in reversed(range(200)):
        keep=(~dd[t]).float()
        gae=rr[t]+.99*keep*nv-v[t]+.99*.95*keep*gae
        adv.append(gae);nv=v[t]
        if t%20==0:e.sync()
    advantages=torch.stack(list(reversed(adv)))
    batch=dict(obs=xs.flatten(0,1),actions=aa.flatten(0,1),old_logp=logp.flatten(0,1),oldv=oldv.flatten(),
         returns=(advantages+v).flatten(),advantages=advantages.flatten(),rewards=rr.flatten(),dones=dd.flatten())
    e.sync()
    torch.save({k:cpu(t) for k,t in batch.items()},ROOT/'data/native-batch-online.pt')
    save('online-collection.json',dict(native_env_seed=701,noise_seed=381,envs=4,steps=200,robots=2,initial_hashes=env.initial['init'],resident_tensors={k:str(v.device) for k,v in batch.items()},counters=e.counters()))
if __name__=='__main__':collect()
