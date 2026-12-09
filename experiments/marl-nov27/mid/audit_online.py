"""Check device-collected advantages and returns using CPU arithmetic on those same states and actions."""
import torch
from resident_ppo import ROOT,save
from mapush_policy import Policy
from run_experiment import moments
from fixed_inputs import metric

def main():
    m,s=moments(Policy().critic.value_normalizer)
    d=torch.load(ROOT/'data/native-batch-online.pt',weights_only=True)
    a=d['advantages'].view(200,8);v=d['oldv'].view(200,8)*s+m
    r=d['rewards'].view(200,8);keep=1.-d['dones'].float().view(200,8)
    gae=r[:-1]+.99*keep[:-1]*v[1:]-v[:-1]+.99*.95*keep[:-1]*a[1:]
    c=torch.load(ROOT/'data/native-batch-cpu.pt',weights_only=True)
    save('online-quality.json',dict(one_step_GAE_recurrence_same_data_excluding_bootstrap_endpoint=metric(gae,a[:-1]),
         return_identity_same_data=metric(a+v,d['returns'].reshape(200,8)),
         independent_collections={k:metric(c[k].float(),d[k].float()) for k in d},
         first_observation_all_agents_exact=torch.equal(c['obs'][:8],d['obs'][:8])))
if __name__=='__main__':main()
