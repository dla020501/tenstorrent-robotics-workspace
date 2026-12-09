"""Author MAPush/Isaac Gym CPU PhysX, one native 4×200 transition PPO batch and a 4×4 environment crossover."""
import json
from pathlib import Path
import numpy as np
import torch
from native_client import NativeBatch
from run_experiment import Policy,TTBackend,ROOT,collect,train,sha,save_json,weight_sha,pairs,metric,moments

@torch.no_grad()
def native_collect(pi,key):
    n=4
    env=NativeBatch(701,n,f'collect-{key}')
    x=torch.from_numpy(env.initial['obs']).reshape(-1,8)
    means,std=moments(pi.critic.value_normalizer)
    generator=torch.Generator().manual_seed(381)
    rows=[]
    for t in range(200):
        dist=pi.distribution(x)
        a=dist.mean+torch.randn(dist.mean.shape,generator=generator)*dist.stddev
        v=pi.value(x)
        step=env.step(a.numpy())
        r=torch.from_numpy(step['reward']).flatten()
        d=torch.from_numpy(step['done']).bool().repeat_interleave(2)
        rows.append((x,a,dist.log_prob(a),v,r,d))
        x=torch.from_numpy(step['obs']).reshape(-1,8)
    nv=pi.value(x)*std+means
    env.close()
    xs,aa,logp,oldv,rr,dd=map(torch.stack,zip(*rows))
    v=oldv*std+means
    adv=torch.zeros_like(v); gae=torch.zeros_like(nv)
    for t in reversed(range(200)):
        keep=(~dd[t]).float()
        gae=rr[t]+.99*keep*nv-v[t]+.99*.95*keep*gae
        adv[t]=gae
        nv=v[t]
    batch=dict(obs=xs.flatten(0,1),actions=aa.flatten(0,1),old_logp=logp.flatten(0,1),oldv=oldv.flatten(),
               returns=(adv+v).flatten(),advantages=adv.flatten(),rewards=rr.flatten(),dones=dd.flatten())
    torch.save(batch,ROOT/'data'/f'native-batch-{key}.pt')
    return batch

def reason(flags):
    if flags['finished_buf']:return 'goal'
    mapping={'time_out_buf':'time_limit','r_term_buff':'roll','p_term_buff':'pitch',
             'z_wave_term_buff':'z_wave','collision_term_buff':'collision','value_exception_buf':'nonfinite'}
    return '+'.join(name for k,name in mapping.items() if flags.get(k,False)) or 'reset'

@torch.no_grad()
def native_eval(pi,trainer,evaluator):
    out=[]
    for seed in (410,411,412,413):
        n=4
        prefix=f'{trainer}-{evaluator}-seed{seed}'
        group_file=ROOT/'native_runs'/f'{prefix}.json'
        if group_file.exists():
            out.extend(json.loads(group_file.read_text()))
            continue
        env=NativeBatch(seed,n,prefix)
        init=env.initial
        obs=init['obs']
        roots=[[v.copy()] for v in init['root']]
        dofs=[[v.copy()] for v in init['dof']]
        acts=[[] for _ in range(n)]
        obss=[[] for _ in range(n)]
        rews=[[] for _ in range(n)]
        flags=[None]*n
        for t in range(1003):
            actions=pi.mean(torch.from_numpy(obs).reshape(-1,8)).numpy().reshape(n,2,3)
            step=env.step(actions)
            for i in range(n):
                if flags[i] is not None:continue
                roots[i].append(step['root'][i].copy()); dofs[i].append(step['dof'][i].copy())
                acts[i].append(actions[i].copy()); obss[i].append(obs[i].copy()); rews[i].append(step['reward'][i].copy())
                if step['done'][i]:
                    flags[i]={k:bool(v[i]) for k,v in step['flags'].items()}
                    assert bool(step['official_first_done'][i])
                    assert bool(step['official_first_finished'][i]) == flags[i]['finished_buf']
            obs=step['obs']
            if all(v is not None for v in flags):break
        env.close()
        assert all(v is not None for v in flags)
        group=[]
        for i in range(n):
            base=f'{prefix}-env{i}'
            path=ROOT/'native_runs'/(base+'.npz')
            rr=np.array(roots[i])
            dist=np.linalg.norm(rr[:,2,:2]-rr[:,3,:2],axis=1)
            np.savez_compressed(path,root=rr,dof=dofs[i],actions=acts[i],observations=obss[i],rewards=rews[i],
                                distance=dist,origin=init['origins'][i],joint_names=init['joint_names'])
            row=dict(trained_on=trainer,evaluated_on=evaluator,seed=seed,env_index=i,initial_sha256=init['init'][i],
                     success=flags[i]['finished_buf'],reason=reason(flags[i]),flags=flags[i],steps=len(acts[i]),
                     distance_m=float(dist[-1]),initial_distance_m=float(dist[0]),min_distance_m=float(dist.min()),
                     displacement_m=float(np.linalg.norm(rr[-1,2,:2]-rr[0,2,:2])),team_return=float(np.asarray(rews[i]).sum(axis=0).mean()),
                     trajectory=str(path.relative_to(ROOT)),trajectory_sha256=sha(path),video=f'native_videos/{base}.mp4')
            group.append(row)
        save_json(group_file,group)
        out.extend(group)
        print(prefix,[(r['reason'],r['steps']) for r in group],flush=True)
    return out

def main():
    torch.set_num_threads(1)
    original=Policy()
    batch=native_collect(original,'cpu')
    initial_sha=weight_sha(original)
    cpu=Policy()
    cpu_losses=train(cpu,batch)
    torch.save(cpu.state_dict(),ROOT/'data/native-cpu-trained.pt')
    eps=native_eval(original,'original','cpu')
    eps+=native_eval(cpu,'cpu','cpu')
    b=TTBackend(0)
    try:
        tt=Policy(backend=b)
        pre=pairs(original,tt,batch['obs'])
        eps+=native_eval(tt,'original','tt')
        before=dict(b.counts)
        tt_losses=train(tt,batch)
        calls={k:v-before.get(k,0) for k,v in b.counts.items()}
        torch.save(tt.state_dict(),ROOT/'data/native-tt-trained.pt')
        tt_cpu=Policy()
        tt_cpu.load_state_dict(tt.state_dict())
        eps+=native_eval(tt_cpu,'tt','cpu')
        eps+=native_eval(tt,'tt','tt')
        cpu_tt=Policy(backend=b)
        cpu_tt.load_state_dict(cpu.state_dict())
        post_tt=pairs(tt_cpu,tt,batch['obs'])
        post_cpu=pairs(cpu,cpu_tt,batch['obs'])
        eps+=native_eval(cpu_tt,'cpu','tt')
        base_result=dict(engine='NVIDIA Isaac Gym Preview CPU PhysX, exact MAPush Go1Object and Go1PushMidWrapper',
                         upstream_commit='0e61e1bac03ed42300b48bb988d4a5b87cdee13b',initial_weight_sha256=initial_sha,
                         eval_seeds=[410,411,412,413],envs_each=4,training_batch_seed=701,training_envs=4,physical_steps=800,
                         training_examples=1600,trainable_parameters=sum(x.numel() for x in tt.parameters() if x.requires_grad),
                         training_data_sha256=sha(ROOT/'data/native-batch-cpu.pt'),epochs=10,training_calls=calls,cpu_losses=cpu_losses,tt_losses=tt_losses,
                         cpu_weight_sha256=weight_sha(cpu),tt_weight_sha256=weight_sha(tt),same_weight={'original':pre,'cpu_trained':post_cpu,'tt_trained':post_tt},
                         matched_training=pairs(cpu,tt_cpu,batch['obs']),episodes=eps,tt=b.statistics())
        save_json(ROOT/'native_experiment.json',base_result)
        online=Policy(backend=b)
        independent=native_collect(online,'tt')
        online_losses=train(online,independent)
        torch.save(online.state_dict(),ROOT/'data/native-online-tt-trained.pt')
        online_episodes=native_eval(online,'tt-online','tt')
        save_json(ROOT/'native_online.json',dict(episodes=online_episodes,losses=online_losses,batch_sha256=sha(ROOT/'data/native-batch-tt.pt'),
                  initial_weight_sha256=initial_sha,tt=b.statistics(),cpu_vs_tt_collection_obs=metric(batch['obs'],independent['obs'])))
    finally:b.close()

if __name__=="__main__":main()
