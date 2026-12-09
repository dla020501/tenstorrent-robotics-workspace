import copy
import time
import numpy as np
import torch
from torch import nn
from .env import MuJoCoVectorEnv
from .policy import load_policy,load_locomotion
from .train import ppo_loss
from .paths import ASSETS
from .status import read_json
from .npu_math import clip_grad_norm_npu


def verify(args,backend,reporter):
    torch.set_num_threads(1);torch.manual_seed(args.seed)
    start=time.perf_counter()
    env=MuJoCoVectorEnv(1,args.seed,training=False,low_noise=False,command=[0,0,0,.2])
    actor,critic=env.observations()
    reference=load_policy(args.checkpoint);low_reference=load_locomotion()
    model=backend.prepare(copy.deepcopy(reference));lower=backend.prepare(copy.deepcopy(low_reference))
    cases=[]
    for batch in [2,32]:
        obs=torch.from_numpy(np.tile(actor.reshape(2,52),(batch//2,1)))+torch.randn(batch,52)*.01
        critic_obs=torch.from_numpy(np.tile(critic.reshape(2,104),(batch//2,1)))+torch.randn(batch,104)*.01
        lowobs=torch.from_numpy(np.tile(env.lower_observations(np.zeros((1,2,3))).reshape(2,45),(batch//2,1)))
        for name,ref,actual,inputs in [('actor',reference.actor,model.actor,obs),('critic',reference.critic,model.critic,critic_obs),('locomotion',low_reference,lower,lowobs)]:
            with torch.no_grad(): expected=ref(inputs)
            result=backend.predict(actual,inputs)
            error=(result-expected).abs()
            cases.append({'model':name,'batch_size':batch,'max_abs_error':error.max().item(),'mean_abs_error':error.mean().item(),'finite':bool(torch.isfinite(result).all()),'passed':torch.allclose(result,expected,rtol=1e-4,atol=1e-4)})
            reporter.progress('CPU 기준과 NPU 추론 대조',len(cases),6)
    # Meaningful VJP check through both actor and critic. std is tested by PPO below.
    reference.zero_grad(set_to_none=True);model.zero_grad(set_to_none=True)
    actor_target=torch.randn_like(reference.actor(obs));critic_target=torch.randn_like(reference.critic(critic_obs))
    ref_loss=(reference.actor(obs)-actor_target).square().mean()+(reference.critic(critic_obs)-critic_target).square().mean()
    ref_loss.backward()
    npu_loss=(model.actor(backend.tensor(obs))-backend.tensor(actor_target)).square().mean()+(model.critic(backend.tensor(critic_obs))-backend.tensor(critic_target)).square().mean()
    npu_loss.backward();backend.sync()
    gradient_cases=[]
    for name,p in model.named_parameters():
        expected=reference.get_parameter(name).grad
        if expected is None: continue
        actual=p.grad.detach().cpu()
        gradient_cases.append({'parameter':name,'max_abs_error':(actual-expected).abs().max().item(),'finite':bool(torch.isfinite(actual).all()),'passed':torch.allclose(actual,expected,rtol=3e-4,atol=3e-4)})
    reporter.progress('PPO 손실·역전파·Adam 1회 대조',0,1)
    reference.zero_grad(set_to_none=True);model.zero_grad(set_to_none=True)
    with torch.no_grad():
        distribution=reference.distribution(obs);actions=distribution.sample()
        old_lp=distribution.log_prob(actions).sum(-1);old_value=reference.critic(critic_obs).squeeze(-1)
        returns=old_value+torch.randn_like(old_value)*.2;advantages=torch.randn(32);advantages=(advantages-advantages.mean())/(advantages.std()+1e-8)
    batch=(obs,critic_obs,actions,old_lp,old_value,returns,advantages)
    ref_optimizer=torch.optim.Adam(reference.parameters(),lr=1e-3);optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
    before={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    cpu_loss,_=ppo_loss(reference,batch);cpu_loss.backward()
    cpu_raw_grads={k:p.grad.detach().clone() for k,p in reference.named_parameters()}
    cpu_norm=nn.utils.clip_grad_norm_(reference.parameters(),1.)
    cpu_grads={k:p.grad.detach().clone() for k,p in reference.named_parameters()}
    ref_optimizer.step()
    loss,_=ppo_loss(model,tuple(backend.tensor(t) for t in batch));loss.backward()
    backend.sync()
    npu_raw_grads={k:p.grad.detach().cpu().clone() for k,p in model.named_parameters()}
    norm=clip_grad_norm_npu(model.parameters(),1.,backend.sync) if backend.name=='tt-xla' else nn.utils.clip_grad_norm_(model.parameters(),1.)
    optimizer.step();backend.sync()
    ppo_gradients=[]
    for name,p in model.named_parameters():
        actual=p.grad.detach().cpu();expected=cpu_grads[name]
        cosine=float(np.clip(torch.nn.functional.cosine_similarity(actual.flatten(),expected.flatten(),dim=0).item(),-1,1))
        ppo_gradients.append({'parameter':name,'max_abs_error':(actual-expected).abs().max().item(),'cosine':cosine,'finite':bool(torch.isfinite(actual).all()),'adam_max_abs_difference':(p.detach().cpu()-reference.get_parameter(name).detach()).abs().max().item()})
    ppo={'cpu_loss':cpu_loss.item(),'npu_loss':loss.detach().cpu().item(),'loss_abs_error':abs(loss.detach().cpu().item()-cpu_loss.item()),'cpu_gradient_norm':cpu_norm.item(),'npu_gradient_norm':norm.detach().cpu().item(),'parameters':ppo_gradients,'weights_changed_max_abs':max((v.detach().cpu()-before[k]).abs().max().item() for k,v in model.state_dict().items()),'finite':all(p['finite'] for p in ppo_gradients)}
    ppo['parity_tolerances']={'loss_atol':1e-4,'gradient_atol':3e-4,'adam_parameter_atol':1e-4}
    ppo['raw_gradient_max_abs_error']=max((npu_raw_grads[k]-v).abs().max().item() for k,v in cpu_raw_grads.items())
    ppo['cpu_recomputed_norm_of_npu_gradients']=torch.linalg.vector_norm(torch.cat([v.reshape(-1) for v in npu_raw_grads.values()])).item()
    # 같은 기울기를 넣은 CPU Adam과 비교해, optimizer 자체 오차와
    # 앞선 역전파에서 발생한 기울기 차이를 구분한다. 이 CPU 계산은 검증 전용이다.
    isolated=copy.deepcopy(reference);isolated.load_state_dict(before)
    isolated_optimizer=torch.optim.Adam(isolated.parameters(),lr=1e-3)
    for name,p in isolated.named_parameters():p.grad=model.get_parameter(name).grad.detach().cpu().clone()
    isolated_optimizer.step()
    ppo['adam_same_gradient_max_abs_error']=max((p.detach().cpu()-isolated.get_parameter(name).detach()).abs().max().item() for name,p in model.named_parameters())
    worst=max(ppo_gradients,key=lambda row:row['adam_max_abs_difference'])
    name=worst['parameter']
    delta=(model.get_parameter(name).detach().cpu()-reference.get_parameter(name).detach()).abs()
    flat_index=int(delta.reshape(-1).argmax())
    ppo['worst_adam_coordinate']={'parameter':name,'flat_index':flat_index,
        'cpu_clipped_gradient':float(cpu_grads[name].reshape(-1)[flat_index]),
        'npu_clipped_gradient':float(model.get_parameter(name).grad.detach().cpu().reshape(-1)[flat_index]),
        'parameter_difference':worst['adam_max_abs_difference']}
    torch.save({'cpu_raw_gradients':cpu_raw_grads,'npu_raw_gradients':npu_raw_grads},reporter.directory/'ppo_gradient_diagnostics.pt')
    ppo['parity_passed']=ppo['finite'] and ppo['loss_abs_error']<=1e-4 and all(g['max_abs_error']<=3e-4 and g['adam_max_abs_difference']<=1e-4 for g in ppo_gradients)
    result={'inference_cases':cases,'gradient_cases':gradient_cases,'max_inference_abs_error':max(c['max_abs_error'] for c in cases),'max_gradient_abs_error':max(c['max_abs_error'] for c in gradient_cases),'inference_passed':all(c['passed'] for c in cases),'gradient_passed':all(c['passed'] for c in gradient_cases),'inference_tolerance':{'atol':1e-4,'rtol':1e-4},'gradient_tolerance':{'atol':3e-4,'rtol':3e-4},'ppo_step':ppo,'ppo_exact_parity_verified':False,'backend_statistics':backend.statistics(),'asset_validation':read_json(ASSETS/'validation_audit.json'),'observation_shapes':{'actor':list(actor.shape),'critic':list(critic.shape)},'physics':env.state_summary(),'wall_seconds':time.perf_counter()-start,'synthetic_numerical_test':True,'full_task_success_verified':False}
    env.close()
    result['ppo_numerical_parity_verified']=ppo['parity_passed']
    result['npu_execution']=backend.execution_proof(model,optimizer)
    if backend.name=='tt-xla' and (not result['npu_execution']['all_learning_tensors_on_npu'] or any(result['npu_execution']['cpu_fallback_counters'].values())):
        raise RuntimeError('Learning tensors left the NPU or a CPU fallback was observed')
    failed=(not result['inference_passed'] or not result['gradient_passed'] or not ppo['parity_passed'])
    reporter.finish(result,'failed' if failed else 'completed')
    if failed: raise RuntimeError('Numerical contract failed. See result.json; no CPU retry was used.')
    return result
