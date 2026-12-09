"""고정된 RSL-RL 원본의 timeout/GAE와 독립 PhysX 초기 시계를 실제 대조한다."""
import ast
import hashlib
import json
from types import SimpleNamespace as NS
from pathlib import Path
import numpy as np
import torch
from ..paths import ROOT,OUTPUTS
from ..report import atomic_json
from ..train import compute_gae
from ..episode_contract import agent_timeouts

REFERENCE=OUTPUTS/'reproduction/rsl_rl_v2_3_0_reference'
PINS={'ppo.py':'ec0286fdbdd30360b21f2bea314f676058793f9241649d30545d656a961a22a2',
      'rollout_storage.py':'456450bbba03f9f5818f9ec43d2f3bd5d14d2d27f4bf2308838dd580f32ffcf0'}


def method(path,cls,name):
    tree=ast.parse(path.read_text());node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls)
    fn=next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name==name);fn.decorator_list=[]
    future=ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)
    scope={'torch':torch};exec(compile(ast.fix_missing_locations(ast.Module(body=[future,fn],type_ignores=[])),str(path),'exec'),scope)
    return scope[name]


def reference_gae(rewards,values,next_values,dones,timeouts,gamma=.99,lam=.95):
    for filename,sha in PINS.items():
        if hashlib.sha256((REFERENCE/filename).read_bytes()).hexdigest()!=sha:raise RuntimeError('고정한 RSL 원본 SHA가 다릅니다.')
    if 'rev: v2.3.0' not in (ROOT/'drail_learning/gitman.yaml').read_text():raise RuntimeError('저장소의 RSL pin이 바뀌었습니다.')
    process=method(REFERENCE/'ppo.py','PPO','process_env_step')
    compute=method(REFERENCE/'rollout_storage.py','RolloutStorage','compute_returns')
    collected=[]
    obj=NS(rnd=None,device='cpu',gamma=gamma,policy=NS(reset=lambda dones:None),
        storage=NS(add_transitions=lambda t:collected.append(t.rewards.clone())))
    for i in range(len(rewards)):
        obj.transition=NS(values=values[i,:,None],clear=lambda:None)
        process(obj,rewards[i],dones[i],{'time_outs':timeouts[i]})
    storage=NS(num_transitions_per_env=len(rewards),values=values[...,None],
        rewards=torch.stack(collected)[...,None],dones=dones[...,None],returns=torch.zeros_like(values[...,None]))
    compute(storage,next_values[-1,:,None],gamma,lam,normalize_advantage=False)
    return storage.advantages[...,0],storage.returns[...,0]


def gae_case():
    generator=torch.Generator().manual_seed(42);rewards=torch.randn(5,4,generator=generator)
    values=torch.randn(5,4,generator=generator);next_values=torch.cat([values[1:],torch.tensor([[4.,-2.,3.,1.]])])
    dones=torch.tensor([[0,1,1,1],[0,0,1,1],[1,0,0,0],[0,1,0,1],[0,0,0,0]],dtype=torch.bool)
    timeouts=torch.tensor([[0,1,0,1],[0,0,0,1],[0,0,0,0],[0,1,0,0],[0,0,0,0]],dtype=torch.bool)
    terminated=dones & ~timeouts
    reference=reference_gae(rewards,values,next_values,dones,timeouts)
    actual=compute_gae(rewards,values,next_values,terminated,dones,timeouts=timeouts)
    maximum=max(float((a-b).abs().max()) for a,b in zip(reference,actual))
    # 이전 포트의 timeout에서 다음 상태 값을 사용하던 규칙도 같은 입력으로 비교한다.
    before=OUTPUTS/'reproduction/episode_training_contract/before-train.py.txt'
    fn=next(n for n in ast.parse(before.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='compute_gae')
    scope={'torch':torch};exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),str(before),'exec'),scope)
    old=scope['compute_gae'](rewards,values,next_values,terminated,dones)
    old_error=max(float((a-b).abs().max()) for a,b in zip(reference,old))
    return {'passed':maximum<1e-6,'source_max_abs_error':maximum,'before_max_abs_error':old_error,
        'rewards':rewards.tolist(),'values':values.tolist(),'next_values':next_values.tolist(),
        'dones':dones.tolist(),'timeouts':timeouts.tolist(),'source_returns':reference[1].tolist(),
        'port_returns':actual[1].tolist(),
        'scope':'동일 transition에서 원본 process_env_step와 compute_returns를 실제 실행한다. 한쪽 실패·timeout·정상 연결·rollout 끝 bootstrap을 포함한다.'}


def timeout_case():
    source=ROOT/'drail_extensions/drail_extensions/core/isaaclab_rsl_rl/utils/vecenv_demarl_wrapper.py'
    fn=method(source,'VecEnvDemarlWrapper','_get_time_outs')
    physical=np.array([[True,False],[False,True],[False,False],[True,True]])
    trunc=np.array([False,False,True,False]);fake=NS(num_agents=2,_debug=False)
    terms={('done' if a==0 else 'done_1'):torch.tensor(physical[:,a]) for a in range(2)}
    truncs={k:torch.tensor(trunc) for k in terms}
    expected=fn(fake,terms,truncs).reshape(2,-1).T.numpy()
    actual=agent_timeouts(physical,trunc)
    return {'passed':bool(np.array_equal(expected,actual)),'agent_terminated':physical.tolist(),
        'truncated':trunc.tolist(),'source_timeouts':expected.tolist(),'port_timeouts':actual.tolist(),
        'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest()}


def native_clock_case(directory):
    from ..physx_vector_env import PhysXVectorEnv
    env=PhysXVectorEnv(2,training=True,low_noise=False,directory=directory/'native_envs')
    try:
        before=[{'qpos':s['qpos'].copy(),'qvel':s['qvel'].copy(),'command_time_left':s['command_time_left'],
                 'external_event_next_times':s['external_event_next_times']} for s in env._states]
        env.set_initial_episode_steps([99,749]);checks=[]
        for old,state in zip(before,env._states):
            checks.append(bool(np.array_equal(old['qpos'],state['qpos']) and np.array_equal(old['qvel'],state['qvel'])
                and abs(old['command_time_left']-state['command_time_left'])<1e-10
                and old['external_event_next_times']==state['external_event_next_times'] and state['event_clock_seconds']==0.))
        _,_,reward,terminated,truncated,info=env.step(np.zeros((2,2,9)),lambda obs:np.zeros((4,12)))
        after_steps=[s['episode_steps'] for s in env._states];times=[s['event_clock_seconds'] for s in env._states]
        after_first={'steps':after_steps,'event_clock_seconds':times,'truncated':truncated.tolist(),
            'terminated':terminated.tolist(),'agent_timeouts':info['agent_timeouts'].tolist()}
        env.reset([1]);reset_time=env._states[1]['event_clock_seconds']
        passed=all(checks) and after_steps==[100,750] and truncated.tolist()==[False,True]
        passed=passed and np.allclose(times,[.02,.02]) and abs(reset_time-.02)<1e-10 and np.isfinite(reward).all()
        return {'passed':bool(passed),'unchanged_physics_and_independent_timers':checks,
            'initial_steps':[99,749],'after_first_step':after_first,'reset_event_clock_seconds':reset_time,
            'scope':'두 실제 PhysX worker의 초기 시계·다음 timeout·reset 후 외력 시간 연속성. 원본 Isaac Lab 엔진 실행은 아니다.'}
    finally:env.close()


def main():
    directory=OUTPUTS/'reproduction/episode_training_contract';directory.mkdir(exist_ok=True)
    gae=gae_case();timeouts=timeout_case();native=native_clock_case(directory)
    source=Path(__file__).read_bytes();(directory/'analysis.py.txt').write_bytes(source)
    result={'passed':gae['passed'] and timeouts['passed'] and native['passed'],
        'gae':gae,'agent_timeouts':timeouts,'native_clock':native,'paper_reproduced':False,
        'reference_manifest':json.loads((REFERENCE/'manifest.json').read_text()),
        'source_sha256':{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in [
            'decplm_mujoco/train.py','decplm_mujoco/env.py','decplm_mujoco/episode_contract.py',
            'decplm_mujoco/physx_training_env.py','decplm_mujoco/physx_vector_env.py']},
        'analysis_sha256':hashlib.sha256(source).hexdigest(),
        'scope':'고정된 RSL-RL v2.3.0·공개 wrapper의 종료 경계와 독립 native 초기 시계 검사. 논문 성능·원본 물리 실행과 동등성은 미확인.'}
    atomic_json(directory/'result.json',result);print(json.dumps({
        'passed':result['passed'],'gae_before_error':gae['before_max_abs_error'],'gae_after_error':gae['source_max_abs_error'],
        'native_clock_passed':native['passed']},ensure_ascii=False))
    if not result['passed']:raise RuntimeError('원본 episode 학습 규약 대조 실패')


if __name__=='__main__':main()
