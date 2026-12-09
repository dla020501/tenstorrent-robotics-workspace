"""Supplementary online TT collection and low-level inference, separate from the fixed-data crossover."""
from pathlib import Path
import torch
from run_experiment import ROOT,Policy,MapushEnv,TTBackend,collect,train,weight_sha,rollout,save_json,metric,sha
from low_level_tt import port_locomotion,place_linears

@torch.no_grad()
def low_parity(env,b):
    env.reset(700)
    pi=Policy()
    records={name:[] for name in ("adapt","body","actuator")}
    for name in records:
        net=getattr(env,name)
        setattr(env, name, CaptureInputs(net,records[name]))
    o=env.observe()
    for step in range(40):
        o,_,done,_=env.step(pi.mean(torch.tensor(o)).numpy())
        if done:break
    results={}
    nets=[]
    for name,inputs in records.items():
        original=getattr(env,name).original
        setattr(env,name,original)
        tt=place_linears(original,b)
        # Hold references to cached parameters until all networks were measured.
        nets.append(tt)
        x=torch.cat(inputs)
        results[name]={"observations":len(x),**metric(original(x),tt(x))}
    # Distinct parameter objects may later reuse Python ids; clear this diagnostic's weight cache.
    for _,device_weight in b.cache.values(): b.tt.deallocate(device_weight)
    b.cache.clear()
    return results

class CaptureInputs(torch.nn.Module):
    def __init__(self,original,logs):
        super().__init__(); self.original=original; self.logs=logs
    def forward(self,x):
        self.logs.append(x.detach().clone())
        return self.original(x)

def main():
    torch.set_num_threads(1)
    b=TTBackend(0)
    try:
        baseline=Policy(backend=b)
        online_batch=collect(baseline,label="tt")
        cpu_batch=torch.load(ROOT/'data/rollout_training_cpu.pt',weights_only=True)
        update=train(baseline,online_batch)
        torch.save(baseline.state_dict(),ROOT/'data/online-tt-trained.pt')
        all_episodes=[]
        all_episodes+=rollout(baseline,"tt-online","tt",folder="extra")
        env=MapushEnv()
        init=Policy(backend=b)
        parity=low_parity(env,b)
        port_locomotion(env,b)
        prior=dict(b.counts)
        # All three frozen walking/actuator networks, plus mid-level actor, now use TT matmuls.
        full=rollout(init,"original","tt-locomotion",env=env,folder="extra")
        calls={k:v-prior.get(k,0) for k,v in b.counts.items()}
        all_episodes+=full
        save_json(ROOT/"extra.json",dict(online_training=dict(collection="TT actor, CPU Newton physics and CPU frozen locomotion, matched seeds and Gaussian noise to CPU collection",
            observations=len(online_batch["obs"]),sha256=sha(ROOT/'data/rollout_training_tt.pt'),training=update,trained_weights_sha256=weight_sha(baseline),
            compared_to_cpu_collection_observations=metric(cpu_batch["obs"],online_batch["obs"])),
            frozen_locomotion=dict(parity=parity,closed_loop_tt_calls=calls,scope="all mid, body, adaptation, actuator MLP matmuls TT; activations, normalizations, MuJoCo CPU"),
            episodes=all_episodes,tt_statistics=b.statistics()))
    finally: b.close()
if __name__=="__main__":main()
