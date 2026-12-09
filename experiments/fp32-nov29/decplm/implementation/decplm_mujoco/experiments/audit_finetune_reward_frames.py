"""기울어진 몸체·첫 스텝·몸체만 회전하는 입력으로 원본 보상과 실제 포트를 대조한다."""
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace,ModuleType
import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from ..env import MuJoCoVectorEnv,CONTROL_DT
from ..paths import ROOT,OUTPUTS
from ..report import atomic_json

SOURCE=ROOT/'drail_extensions/drail_extensions/research_bikram/mdp/rewards.py'
WEIGHTS={'position_tracking':.5,'position_tracking_fine_grained':.25,
         'outside_distance_timed_penalty':-.5,'box_contact_frame_angular_velocity_penalty':-.1}


def audit_math_reference():
    path=Path('/tmp/decplm-isaaclab-reference/utils/math.py')
    tree=ast.parse(path.read_text());names={'quat_conjugate','axis_angle_from_quat','quat_mul','quat_box_minus'}
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    for node in nodes:node.decorator_list=[]
    scope={'torch':torch};exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(path),'exec'),scope)
    q=Rotation.random(64,random_state=np.random.RandomState(42)).as_quat()[:,[3,0,1,2]]
    previous=Rotation.random(64,random_state=np.random.RandomState(43)).as_quat()[:,[3,0,1,2]];previous[0]=0.
    actual=scope['quat_box_minus'](torch.tensor(q),torch.tensor(previous)).numpy()
    expected=np.zeros((64,3));expected[1:]=(Rotation.from_quat(q[1:,[1,2,3,0]])*Rotation.from_quat(previous[1:,[1,2,3,0]]).inv()).as_rotvec()
    error=float(np.max(np.abs(actual-expected)))
    return {'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'cases':64,
        'max_abs_error_against_scipy':error,'zero_history_result':actual[0].tolist(),
        'passed':bool(error<1e-12 and not actual[0].any())}


def released_terms():
    tree=ast.parse(SOURCE.read_text());names=['pos_rel_reward_tanh','outside_distance_timed_penalty','ang_vel_timed_penalty']
    nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in names]
    def quat_box_minus(current,previous):
        # SciPy 회전 차이로 독립 대조한다. 원본 zero history의 결과는 zero vector다.
        q=current.numpy();p=previous.numpy();answer=np.zeros((len(q),3))
        valid=np.linalg.norm(p,axis=-1)>0
        if valid.any():
            answer[valid]=(Rotation.from_quat(q[valid][:,[1,2,3,0]])*Rotation.from_quat(p[valid][:,[1,2,3,0]]).inv()).as_rotvec()
        return torch.as_tensor(answer,dtype=current.dtype)
    future=ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)
    module=ast.fix_missing_locations(ast.Module(body=[future,*nodes],type_ignores=[]))
    scope={'torch':torch,'ManagerTermBase':object,'SceneEntityCfg':lambda name:SimpleNamespace(name=name),
           'math_utils':SimpleNamespace(quat_box_minus=quat_box_minus)}
    exec(compile(module,str(SOURCE),'exec'),scope)
    return {name:scope[name] for name in names}


def reference_terms(env,previous_quaternions):
    classes=released_terms();result={k:[] for k in WEIGHTS};d=env.data[0]
    fake=SimpleNamespace(episode_length_buf=torch.tensor([round(env.elapsed[0]/CONTROL_DT)]),step_dt=CONTROL_DT)
    for a,b in enumerate(env.base_ids):
        box_r=Rotation.from_quat(d.xquat[env.box_id][[1,2,3,0]]).as_matrix()
        base_r=Rotation.from_quat(d.xquat[b][[1,2,3,0]]).as_matrix()
        operation=d.xpos[env.box_id]+box_r@np.array([(-1 if a==0 else 1)*.6667,0,0])
        relative=base_r.T@(operation-d.xpos[b]);_,world_q,_,_=env._frames(0,a)
        frame=SimpleNamespace(data=SimpleNamespace(target_pos_source=torch.tensor(relative[None,None]),target_quat_w=torch.tensor(world_q[None,None])))
        term=classes['pos_rel_reward_tanh'].__new__(classes['pos_rel_reward_tanh'])
        term._frame=frame;term._target_frame_idx=0;term._axes=torch.tensor([0,1])
        for name,std in [('position_tracking',2.),('position_tracking_fine_grained',.2)]:
            result[name].append(float(term(fake,std,None,'operation',axes='xy',min_distance=.15)[0]))
        term=classes['outside_distance_timed_penalty'].__new__(classes['outside_distance_timed_penalty'])
        term._frame=frame;term._target_frame_idx=0;term._axes=torch.tensor([0,1])
        result['outside_distance_timed_penalty'].append(float(term(fake,None,'operation',axes='xy',min_distance=.1,time_range=(2.,float('inf')))[0]))
        term=classes['ang_vel_timed_penalty'].__new__(classes['ang_vel_timed_penalty'])
        term._frame=frame;term._target_frame_idx=0;term._target_quat_w=torch.tensor(previous_quaternions[a][None])
        result['box_contact_frame_angular_velocity_penalty'].append(float(term(fake,None,'contact',time_range=(-.01,4.))[0]))
    return {k:float(np.mean(v))*WEIGHTS[k]*CONTROL_DT for k,v in result.items()}


def cases(env):
    rows=[]
    env.reset();env.elapsed[:]=.02
    rows.append(('first_step',reference_terms(env,np.zeros((2,4))),env.rewards(np.zeros((1,2,3)))[1]))
    env.reset();env.elapsed[:]=3.
    for a,adr in enumerate(env.base_qadr):
        env.data[0].qpos[adr]+=.03
        q=Rotation.from_euler('xyz',[0,.4,a*np.pi]).as_quat()
        env.data[0].qpos[adr+3:adr+7]=q[[3,0,1,2]]
    mujoco.mj_forward(env.model,env.data[0]);previous=np.array([env._frames(0,a)[1] for a in range(2)])
    env.previous_contact_quat[0]=previous
    rows.append(('tilted_base',reference_terms(env,previous),env.rewards(np.zeros((1,2,3)))[1]))
    # payload는 고정하고 base만 추가 회전시켜, 기존부터 올바른 world 회전 벌점도 보호한다.
    env.elapsed[:]=3.02
    for a,adr in enumerate(env.base_qadr):
        q=Rotation.from_euler('xyz',[.2,.1,a*np.pi+.3]).as_quat();env.data[0].qpos[adr+3:adr+7]=q[[3,0,1,2]]
    mujoco.mj_forward(env.model,env.data[0])
    rows.append(('base_only_rotation',reference_terms(env,previous),env.rewards(np.zeros((1,2,3)))[1]))
    return [{'case':name,'source':expected,'port':{k:actual[k] for k in WEIGHTS},
        'max_weighted_abs_error':max(abs(expected[k]-actual[k]) for k in WEIGHTS)} for name,expected,actual in rows]


def main():
    directory=OUTPUTS/'reproduction/finetune_reward_frames';directory.mkdir(exist_ok=True)
    math_check=audit_math_reference()
    before=directory/'before-env.py.txt'
    module=ModuleType('decplm_mujoco._before_reward_frames');module.__package__='decplm_mujoco'
    exec(compile(before.read_text(),str(before),'exec'),module.__dict__)
    env=MuJoCoVectorEnv(low_noise=False);legacy=module.MuJoCoVectorEnv(low_noise=False)
    try:
        old=cases(legacy);new=cases(env)
    finally:env.close();legacy.close()
    result={'before':old,'after':new,'pinned_math_check':math_check,
        'passed':math_check['passed'] and all(v['max_weighted_abs_error']<1e-12 for v in new),
        'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'port_sha256':hashlib.sha256((ROOT/'decplm_mujoco/env.py').read_bytes()).hexdigest(),
        'math_reference_url':'https://github.com/isaac-sim/IsaacLab/blob/0b826f7297c617b8f2741c0a14764f68b9a07d0f/source/isaaclab/isaaclab/utils/math.py',
        'changes':['operation의 world XY를 source base XY로 수정','첫 보상 스텝 quaternion history를 원본 zero history와 같은 결과로 수정'],
        'already_correct':'접촉 프레임 회전속도의 world 좌표계는 기존에도 올바르며 몸체만 회전하는 경우로 보호한다.',
        'paper_reproduced':False,'scope':'네 보상 항의 산식·초기 상태 대조. 실제 물리 센서·전체 27항·논문 성능 동등성을 뜻하지 않는다.'}
    atomic_json(directory/'result.json',result);print(json.dumps(result,ensure_ascii=False))
    if not result['passed']:raise RuntimeError('원본 reward frame 계산 대조 실패')


if __name__=='__main__':main()
