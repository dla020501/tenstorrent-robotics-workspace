"""PPO with a decentralized shared actor and centralized two-agent critic."""
import copy
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .env import MuJoCoVectorEnv,CONTROL_DT
from .policy import load_policy,load_locomotion
from .report import atomic_json,Reporter
from .npu_math import gaussian_statistics,mean_fp32,clip_grad_norm_npu
from .training_init import build_optimizer


def ppo_loss(policy,batch,entropy_coef=.005):
    obs,critic_obs,actions,old_logprob,old_value,returns,advantages=batch
    dist=policy.distribution(obs)
    policy._ppo_mean=dist.mean.detach()
    policy._ppo_std=dist.stddev.detach()
    npu=getattr(policy,'_npu_training',False)
    if npu:
        logprob,entropy=gaussian_statistics(dist.mean,policy.std.clamp(min=1e-8),actions)
        average=mean_fp32
    else:
        logprob=dist.log_prob(actions).sum(-1)
        entropy=dist.entropy().sum(-1)
        average=torch.mean
    values=policy.critic(critic_obs).squeeze(-1)
    ratio=torch.exp(logprob-old_logprob)
    surrogate=average(torch.maximum(-advantages*ratio,-advantages*ratio.clamp(.8,1.2)))
    clipped_value=old_value+(values-old_value).clamp(-.2,.2)
    residual,clipped_residual=values-returns,clipped_value-returns
    if npu:
        value_loss=average(torch.maximum(residual*residual,clipped_residual*clipped_residual))
    else:
        value_loss=average(torch.maximum(residual.square(),clipped_residual.square()))
    total=surrogate+value_loss-entropy_coef*average(entropy)
    return total,{'policy_loss':surrogate,'value_loss':value_loss,'entropy':entropy.mean()}


def cpu_tree(value):
    if torch.is_tensor(value): return value.detach().cpu().clone()
    if isinstance(value,dict): return {key:cpu_tree(v) for key,v in value.items()}
    if isinstance(value,list): return [cpu_tree(v) for v in value]
    if isinstance(value,tuple): return tuple(cpu_tree(v) for v in value)
    return value


def training_execution_proof(backend,policy,optimizer,args):
    proof=backend.execution_proof(policy,optimizer)
    if getattr(args,'physics_engine','mujoco')=='physx':
        proof['host_work'][0]='독립 CPU PhysX worker 물리·관측·보상 / MuJoCo는 FK·렌더링만'
    return proof


def save_checkpoint(policy,optimizer,iteration,reporter,config):
    path=reporter.directory/'checkpoint.pt';temporary=path.with_suffix('.tmp')
    runtime='cpu_physx_tenstorrent' if config.get('physics_engine')=='physx' else 'mujoco_tenstorrent'
    torch.save({'model_state_dict':cpu_tree(policy.state_dict()),'optimizer_state_dict':cpu_tree(optimizer.state_dict()),'iter':iteration,'infos':{'runtime':runtime,'config':config,'original_simulator_equivalence':False}},temporary)
    temporary.replace(path)
    return path


def compute_gae(rewards,values,next_values,terminated,dones,gamma=.99,lam=.95,timeouts=None):
    """RSL-RL v2.3.0처럼 timeout 보상에 현재 critic 값을 더한다.

    함께 reset된 정상 로봇의 timeout도 호출자가 전달한다. done에서는 다음
    episode의 값과 advantage가 섞이지 않는다. 원본의 bootstrap 선택을 따른다.
    """
    if timeouts is None:timeouts=dones & ~terminated
    if torch.any(timeouts & ~dones):raise ValueError('timeout은 종료된 transition에만 설정합니다.')
    adjusted_rewards=rewards+gamma*values*timeouts
    advantages=torch.zeros_like(rewards)
    running=torch.zeros_like(rewards[0])
    for step in range(rewards.shape[0]-1,-1,-1):
        delta=adjusted_rewards[step]+gamma*next_values[step]*(~dones[step])-values[step]
        running=delta+gamma*lam*(~dones[step])*running
        advantages[step]=running
    returns=advantages+values
    return returns-values,returns


def minibatch_indices(size,num_mini_batches,num_epochs,rng):
    """공개 storage처럼 rollout당 한 번 섞고 모든 epoch에서 재사용한다.

    나누어떨어지지 않는 마지막 샘플은 원본과 같이 제외한다. 난수 생성은
    명시적인 CPU NumPy 선택이며 원본 torch 난수열과의 일치를 뜻하지 않는다.
    """
    if num_epochs<1 or num_mini_batches<1 or size<num_mini_batches:raise ValueError('잘못된 미니배치 크기')
    batch_size=size//num_mini_batches;indices=rng.permutation(num_mini_batches*batch_size)
    for _ in range(num_epochs):
        for i in range(num_mini_batches):yield indices[i*batch_size:(i+1)*batch_size]


def collect_rollout(env,policy,lower,backend,steps,observations,rng,reporter):
    actor,critic=observations
    entries=[];term_means={};completed=0
    std=policy.std.detach().cpu().clamp(min=1e-8)
    def lower_fn(lowobs): return backend.predict(lower,torch.from_numpy(lowobs.reshape(-1,45))).numpy()
    for step in range(steps):
        obs=torch.from_numpy(actor.reshape(-1,52).copy());critic_obs=torch.from_numpy(critic.reshape(-1,104).copy())
        mu=backend.predict(policy.actor,obs)
        value=backend.predict(policy.critic,critic_obs).squeeze(-1)
        # CPU sampling is explicit; NPU Normal.sample is supported separately.
        eps=torch.from_numpy(rng.standard_normal(mu.shape).astype(np.float32))
        actions=mu+std*eps
        if backend.name=='tt-xla':
            # 과거·현재 확률에 동일한 NPU 수식을 써서 계산 경로 차이가 PPO 비율에 섞이지 않게 한다.
            with torch.no_grad():
                old_logprob,_=gaussian_statistics(backend.tensor(mu),backend.tensor(std),backend.tensor(actions))
            backend.sync();old_logprob=old_logprob.cpu()
        else:
            old_logprob=torch.distributions.Normal(mu,std.expand_as(mu),validate_args=False).log_prob(actions).sum(-1)
        actor_next,critic_next,reward,terminated,truncated,info=env.step(actions.numpy(),lower_fn)
        next_value=backend.predict(policy.critic,torch.from_numpy(critic_next.reshape(-1,104).copy())).squeeze(-1)
        terminal=np.asarray(info.get('agent_terminated',np.repeat(terminated[:,None],2,axis=1)),dtype=bool).reshape(-1)
        done=np.repeat(terminated|truncated,2)
        timeouts=np.asarray(info.get('agent_timeouts',done & ~terminal),dtype=bool).reshape(-1)
        entries.append({'obs':obs,'critic':critic_obs,'actions':actions,'logprob':old_logprob,'value':value,'next_value':next_value,'reward':torch.from_numpy(reward.reshape(-1).copy()),'terminated':torch.from_numpy(terminal),'done':torch.from_numpy(done),'timeouts':torch.from_numpy(timeouts),'mu':mu,'std':std.expand_as(mu).clone()})
        for name,value_term in info['reward_terms'].items(): term_means[name]=term_means.get(name,0)+value_term/steps
        ids=np.flatnonzero(terminated|truncated);completed+=len(ids)
        if len(ids): actor_next,critic_next=env.reset(ids)
        actor,critic=actor_next,critic_next
        if step==0 or (step+1)%4==0: reporter.progress('물리 rollout / 정책 추론',step+1,steps,physics=env.state_summary())
    advantages,returns=compute_gae(*(torch.stack([entry[name] for entry in entries]) for name in ['reward','value','next_value','terminated','done']),
        timeouts=torch.stack([entry['timeouts'] for entry in entries]))
    for index,entry in enumerate(entries):
        entry['advantage']=advantages[index]
        entry['returns']=returns[index]
    fields={name:torch.cat([entry[name] for entry in entries]) for name in ['obs','critic','actions','logprob','value','returns','advantage','mu','std']}
    adv=fields['advantage'];fields['advantage']=(adv-adv.mean())/(adv.std()+1e-8)
    return fields,(actor,critic),float(torch.stack([entry['reward'] for entry in entries]).mean()),term_means,completed


def train(args,backend,reporter):
    torch.set_num_threads(1);torch.manual_seed(args.seed)
    rng=np.random.default_rng(args.seed)
    policy=backend.prepare(load_policy(args.checkpoint));lower=backend.prepare(load_locomotion())
    optimizer,initialization=build_optimizer(policy,args.checkpoint,getattr(args,'optimizer_mode','checkpoint'),args.learning_rate)
    atomic_json(reporter.directory/'initialization.json',initialization)
    initial_parameters=cpu_tree(policy.state_dict())
    profile=getattr(args,'reward_profile','finetune')
    from .constellation_env import environment_for_profile
    env_class,spec=environment_for_profile(profile)
    atomic_json(reporter.directory/'reward_spec.json',spec)
    if getattr(args,'physics_engine','mujoco')=='physx':
        from .physx_vector_env import PhysXVectorEnv
        env=PhysXVectorEnv(args.num_envs,args.seed,training=True,low_noise=not args.no_low_noise,
            episode_seconds=getattr(args,'episode_seconds',15.),reward_profile=profile,directory=reporter.directory/'native_envs')
    else:env=env_class(args.num_envs,args.seed,training=True,low_noise=not args.no_low_noise,episode_seconds=getattr(args,'episode_seconds',15.))
    randomized_initial_clock=not getattr(args,'no_random_initial_episode_length',False)
    if randomized_initial_clock:
        # 원본 runner는 첫 episode counter만 U[0,max_steps)로 바꾼다.
        # 별도 CPU 난수열을 사용해 물성·행동 샘플링과 분리한다.
        clock_rng=np.random.default_rng(np.random.SeedSequence([args.seed,7]))
        initial_steps=clock_rng.integers(round(env.episode_seconds/CONTROL_DT),size=args.num_envs)
        observations=env.set_initial_episode_steps(initial_steps)
    else:initial_steps=np.zeros(args.num_envs,dtype=np.int64);observations=env.observations()
    atomic_json(reporter.directory/'initial_episode_clock.json',{'enabled':randomized_initial_clock,
        'initial_steps':initial_steps.tolist(),'initial_seconds':(initial_steps*CONTROL_DT).tolist(),
        'rng':'NumPy SeedSequence(seed,7); 원본 torch 난수열과 bitwise 동등성은 아님',
        'physics_advanced':False,'timeout_bootstrap':'r_t + gamma * V(s_t) * time_outs; RSL-RL v2.3.0'})
    atomic_json(reporter.directory/'environment_spec.json',env.physics_config)
    metrics=[];start=time.perf_counter();iteration=0
    config={key:(str(value) if isinstance(value,Path) else value) for key,value in vars(args).items() if key not in ('output_dir',)}
    state='completed';evaluations=[]
    try:
        for iteration in range(1,args.iterations+1):
            rollout,observations,mean_reward,reward_terms,episodes=collect_rollout(env,policy,lower,backend,args.rollout_steps,observations,rng,reporter)
            losses={'policy_loss':0.,'value_loss':0.,'entropy':0.};updates=0;grad_norms=[];kl_values=[]
            size=rollout['obs'].shape[0]
            # 설치된 XLA randperm 대신 CPU 순열을 만들되 원본의 epoch 재사용을 유지한다.
            for ids in minibatch_indices(size,args.minibatches,args.epochs,rng):
                batch=tuple(backend.tensor(rollout[name][ids]) for name in ['obs','critic','actions','logprob','value','returns','advantage'])
                optimizer.zero_grad(set_to_none=True)
                total,values=ppo_loss(policy,batch)
                # Host-side adaptive scheduler is a control decision, not a missing op.
                new_mu=policy._ppo_mean.cpu()
                new_std=policy._ppo_std.cpu()
                old_mu,old_std=rollout['mu'][ids],rollout['std'][ids]
                kl=torch.sum(torch.log(new_std/old_std+1e-5)+(old_std.square()+(old_mu-new_mu).square())/(2*new_std.square())-.5,-1).mean().item()
                kl_values.append(kl)
                lr=optimizer.param_groups[0]['lr']
                if kl>.02: lr=max(1e-5,lr/1.5)
                elif 0<kl<.005: lr=min(.01,lr*1.5)
                for group in optimizer.param_groups: group['lr']=lr
                total.backward()
                # 역전파 그래프를 NPU에서 먼저 완료한 뒤 clipping/optimizer를 실행한다.
                backend.sync()
                grad_norm=clip_grad_norm_npu(policy.parameters(),1.,backend.sync) if backend.name=='tt-xla' else nn.utils.clip_grad_norm_(policy.parameters(),1.)
                optimizer.step();backend.sync()
                total_value=float(total.detach().cpu())
                if not np.isfinite(total_value): raise FloatingPointError('Non-finite PPO loss')
                grad_norm_value=float(grad_norm.detach().cpu())
                if not np.isfinite(grad_norm_value): raise FloatingPointError('Non-finite PPO gradient')
                if backend.name=='tt-xla' and any(backend.statistics()['xla_cpu_fallback_counters'].values()):
                    raise RuntimeError('Unexpected XLA CPU fallback; stopped instead of accepting silent placement change')
                if backend.name=='tt-xla' and not backend.execution_proof(policy,optimizer)['all_learning_tensors_on_npu']:
                    raise RuntimeError('Parameters, gradients or Adam moments left the NPU')
                for name,value in values.items(): losses[name]+=float(value.detach().cpu())
                grad_norms.append(grad_norm_value);updates+=1
                reporter.progress('PPO 학습 / 가중치 갱신',updates,args.epochs*args.minibatches,iteration=iteration,total_iterations=args.iterations,physics=env.state_summary())
            metric={'iteration':iteration,'mean_reward':mean_reward,**{name:value/updates for name,value in losses.items()},'gradient_norm':float(np.mean(grad_norms)),'mean_kl':float(np.mean(kl_values)),'learning_rate':optimizer.param_groups[0]['lr'],'completed_episodes':episodes,'rollout_samples':size,'elapsed_seconds':time.perf_counter()-start,'reward_terms':reward_terms}
            metrics.append(metric);reporter.metric(metric)
            if iteration==1 or iteration%args.checkpoint_every==0:
                atomic_json(reporter.directory/'execution_proof.json',{'iteration':iteration,'backend_statistics':backend.statistics(),'npu_execution':training_execution_proof(backend,policy,optimizer,args)})
            if iteration%args.checkpoint_every==0: save_checkpoint(policy,optimizer,iteration,reporter,config)
            if getattr(args,'eval_every',0) and (iteration%args.eval_every==0 or iteration==args.iterations):
                # 별도 환경에서 평가하므로 학습 환경의 상태·난수열을 건드리지 않는다.
                from .evaluate import evaluate
                checkpoint=save_checkpoint(policy,optimizer,iteration,reporter,config)
                eval_args=copy.copy(args)
                eval_args.checkpoint=checkpoint;eval_args.num_envs=1
                eval_args.steps=args.eval_steps;eval_args.render=True;eval_args.render_every=5
                eval_args.vx=eval_args.vy=eval_args.wz=0.;eval_args.height=.2
                evaluation=evaluate(eval_args,backend,Reporter(reporter.directory/'evaluations'/f'iteration-{iteration:06d}','eval',backend.name))
                evaluations.append({'iteration':iteration,**evaluation})
                atomic_json(reporter.directory/'evaluations.json',evaluations)
                reporter.progress('중간 평가 완료 / 다음 학습 준비',iteration,args.iterations,iteration=iteration,total_iterations=args.iterations)
    except KeyboardInterrupt:
        state='stopped'
    finally:
        checkpoint=save_checkpoint(policy,optimizer,iteration,reporter,config)
        physics=env.state_summary();env.close()
    final=cpu_tree(policy.state_dict())
    change=max((final[key]-initial_parameters[key]).abs().max().item() for key in initial_parameters)
    return reporter.finish({'physics_engine':getattr(args,'physics_engine','mujoco'),'initialization':initialization,'iterations_completed':len(metrics),'metrics':metrics,'evaluations':evaluations,'checkpoint':str(checkpoint),'weights_changed_max_abs':change,'finite_parameters':all(torch.isfinite(value).all().item() for value in final.values()),'backend_statistics':backend.statistics(),'npu_execution':training_execution_proof(backend,policy,optimizer,args),'physics':physics,'wall_seconds':time.perf_counter()-start,'convergence_verified':False,'experimental':backend.name=='tt-xla'},state)
