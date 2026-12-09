"""공개 finetune 설정을 읽고 27개 보상의 실제 함수·이력·시간 경계를 대조한다.

Isaac Lab 전체 런타임을 실행하는 검사는 아니다. 원본 AST 본문을 바꾸지 않고
설정 컨테이너와 센서 입력만 제공한다. 물리 센서 입력의 동등성은 별도 검사다.
"""
import ast
import copy
import hashlib
import inspect
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS
import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from ..convert_assets import ARM_JOINT_NAMES
from ..env import MuJoCoVectorEnv,CONTROL_DT
from ..paths import ROOT,OUTPUTS
from ..report import atomic_json

SOURCE=ROOT/'drail_extensions/drail_extensions/research_bikram/mdp/rewards.py'
TASKS=ROOT/'drail_extensions/drail_extensions/research_bikram/tasks/go2_d1_box_saw'
MATH=Path('/tmp/decplm-isaaclab-reference/utils/math.py')


def extract(path,names,scope):
    tree=ast.parse(path.read_text());nodes=[]
    for node in tree.body:
        if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in names:
            node.decorator_list=[];nodes.append(node)
    if {n.name for n in nodes}!=set(names):raise ValueError(f'원본 함수가 없습니다: {names}')
    future=ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future,*nodes],type_ignores=[])),str(path),'exec'),scope)


class Config(NS):
    def __init__(self,name=None,**kwargs):
        super().__init__(**kwargs)
        if name is not None:self.name=name
    def replace(self,**kwargs):
        result=copy.deepcopy(self);result.__dict__.update(kwargs);return result


def configclass(cls):
    """설정의 상속·복사·post_init만 제공한다. Isaac Lab 엔진을 흉내내지 않는다."""
    def init(self):
        for base in reversed(type(self).__mro__):
            for name,value in vars(base).items():
                if not name.startswith('_') and not callable(value):setattr(self,name,copy.deepcopy(value))
        if hasattr(self,'__post_init__'):self.__post_init__()
    cls.__init__=init;cls.replace=Config.replace;return cls


class ManagerTerm:
    def __init__(self,cfg,env):self.device='cpu'


class Mdp(NS):
    def __getattr__(self,name):
        # 상위 설정에서 선언 후 finetune에서 교체되는 비활성 함수는 실행하지 않는다.
        return name


def released_reference():
    math_scope={'torch':torch}
    extract(MATH,['normalize','quat_conjugate','axis_angle_from_quat','quat_mul','yaw_quat',
                  'quat_box_minus','quat_apply','quat_apply_inverse'],math_scope)
    scope={'torch':torch,'ManagerTermBase':ManagerTerm,'SceneEntityCfg':Config,
           'math_utils':NS(**{k:v for k,v in math_scope.items() if callable(v)})}
    names=['action_smoothness_penalty','joint_acceleration_penalty','joint_torques_penalty',
        'joint_velocity_penalty','body_acceleration_penalty','pos_rel_reward_tanh',
        'orientation_rel_reward_tanh','heading_rel_reward_tanh','action_timed_penalty',
        'outside_distance_timed_penalty','pos_rel_reward_tanh_mean','pos_rel_timed_reward_tanh_mean',
        'cosine_similarity_timed_reward_tanh','has_contact','has_contact_with_time_range',
        'lost_contact_penalty','lost_contact_with_time_range_penalty','lin_vel_timed_penalty',
        'ang_vel_timed_penalty','frame_height_threshold_timed_penalty',
        'track_lin_vel_xy_exp_timed_reward','track_ang_vel_z_exp_timed_reward',
        'asset_root_commanded_height_gaussian','asset_commanded_height_gaussian_timed_reward',
        'zero_velocity_action_penalty','base_orientation_penalty']
    extract(SOURCE,names,scope)
    cfg_scope={'mdp':Mdp(**{n:scope[n] for n in names}),'configclass':configclass,'RewGroup':Config,
        'RewTerm':Config,'SceneEntityCfg':Config,'ARM_JOINT_NAMES':ARM_JOINT_NAMES,'math':math}
    configs=[('go2_d1_marl_box_reach','Rewards_Penalties_Cfg'),
             ('go2_d1_marl_box_reach','RewardsCfg'),('go2_d1_marl_box_reach_and_touch','RewardsCfg'),
             ('go2_d1_marl_box_reach_touch_lift_and_move','RewardsCfg'),
             ('go2_d1_marl_box_reach_touch_lift_and_move_finetuning','RewardsCfg')]
    paths=[]
    for directory,name in configs:
        path=TASKS/directory/(directory+'_env_cfg.py');paths.append(path)
        if name=='Rewards_Penalties_Cfg':extract(path,['_update_term_params'],cfg_scope)
        extract(path,[name],cfg_scope)
        cfg_scope[name]=configclass(cfg_scope[name])
        cfg_scope[directory+'_env_cfg']=NS(RewardsCfg=cfg_scope.get('RewardsCfg'))
    cfg=cfg_scope['RewardsCfg']()
    groups=[{k:v for k,v in vars(group).items() if isinstance(v,Config) and hasattr(v,'func')}
            for group in [cfg.reward,cfg.reward_1]]
    if len(groups[0])!=27 or groups[0].keys()!=groups[1].keys():raise RuntimeError('원본 설정 보상 수 불일치')
    if not all(callable(t.func) for g in groups for t in g.values()):raise RuntimeError('비활성 함수가 남았습니다.')
    return groups,{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in dict.fromkeys(paths)}


def tensor(value):return torch.tensor(np.asarray(value),dtype=torch.float64)


def source_inputs(env,processed):
    """동일 상태에서 원본 frame/sensor/action 데이터 구조를 작성한다."""
    d=env.data[0];box_r=Rotation.from_quat(d.xquat[env.box_id][[1,2,3,0]])
    scene={};actions={};commands={};sensors={}
    acceleration=env._box_acceleration_norm(0,env._velocity(d,env.box_id,False))
    velocity=env._velocity(d,env.box_id,True)
    scene['box']=NS(data=NS(root_pos_w=tensor(d.xpos[env.box_id][None]),
        root_lin_vel_b=tensor(velocity[None,3:]),root_ang_vel_b=tensor(velocity[None,:3]),
        body_acc_w=tensor([[[acceleration,0,0,0,0,0]]]),
        projected_gravity_b=tensor(box_r.inv().apply([0,0,-1])[None])))
    for a,b in enumerate(env.base_ids):
        suffix='' if a==0 else '_1';base_r=Rotation.from_quat(d.xquat[b][[1,2,3,0]])
        cp=box_r.apply(env.contact_offsets[0,a])+d.xpos[env.box_id]
        cq=box_r*Rotation.from_quat(env.contact_rotations[0,a][[1,2,3,0]])
        op=box_r.apply([(-1 if a==0 else 1)*.6667,0,0])+d.xpos[env.box_id]
        oq=box_r*Rotation.from_euler('z',a*np.pi)
        names=['box_operation_frame'+suffix,'box_contact_frame'+suffix]
        world_pos=np.stack([op,cp]);world_quat=np.stack([oq.as_quat(),cq.as_quat()])[:,[3,0,1,2]]
        relative_q=(base_r.inv()*Rotation.from_quat(world_quat[:,[1,2,3,0]])).as_quat()[:,[3,0,1,2]]
        base_frame=NS(_target_frame_names=names,data=NS(
            target_pos_source=tensor(base_r.inv().apply(world_pos-d.xpos[b])[None]),
            target_quat_source=tensor(relative_q[None]),target_pos_w=tensor(world_pos[None]),
            target_quat_w=tensor(world_quat[None]),source_quat_w=tensor(d.xquat[b][None])))
        pad_r=Rotation.from_quat(d.xquat[env.pad_ids[a]][[1,2,3,0]])
        scene['robot_base_frame'+suffix]=base_frame
        scene['arm_contactpad_frame'+suffix]=NS(_target_frame_names=['box_contact_frame'+suffix],data=NS(
            target_pos_source=tensor(pad_r.inv().apply(cp-d.xpos[env.pad_ids[a]])[None,None]),
            source_quat_w=tensor(d.xquat[env.pad_ids[a]][None]),target_quat_w=tensor(world_quat[None,1:])))
        acc,effort,dq=env._joint_reward_inputs(0,a)
        scene['robot'+suffix]=NS(data=NS(joint_acc=tensor(acc[None]),applied_torque=tensor(effort[None]),joint_vel=tensor(dq[None])))
        for kind,sl in [('leg_action',slice(0,3)),('arm_action',slice(3,9))]:
            actions[kind+suffix]=NS(raw_actions=tensor(env.upper_actions[0,a,sl][None]),
                previous_raw_actions=tensor(env.previous_upper[0,a,sl][None]),
                processed_actions=tensor(processed[0,a][None] if kind=='leg_action' else env.upper_actions[0,a,sl][None]))
        history=np.asarray(env.contact_history[0])[:,a] if env.contact_history[0] else np.zeros(3)
        forces=np.zeros((1,len(history),1,1,3));forces[0,:,0,0,0]=history
        sensors['contact_sensor_contactpad'+suffix]=NS(
            cfg=NS(filter_prim_paths_expr=['/World/envs/env_.*/box']),data=NS(force_matrix_w_history=tensor(forces)))
        commands['box_command'+suffix]=tensor(env.command)
    class Scene(dict):pass
    scene=Scene(scene);scene.env_origins=torch.zeros(1,3,dtype=torch.float64);scene.env_regex_ns='/World/envs/env_.*';scene.sensors=sensors
    return NS(scene=scene,action_manager=NS(get_term=lambda n:actions[n]),
        command_manager=NS(get_command=lambda n:commands[n]),step_dt=CONTROL_DT,
        episode_length_buf=torch.tensor([env.episode_steps[0]]),num_envs=1,device='cpu')


def compare_case(env,groups,step,rng,initial=False):
    env.episode_steps[:]=step;env.elapsed[:]=step*CONTROL_DT;d=env.data[0]
    # 2초/4초 경계, 비대칭 자세·접촉 이력·행동과 이전 상태를 같은 입력으로 검사한다.
    for adr in [*env.base_qadr,env.box_qadr]:
        q=Rotation.from_euler('xyz',rng.uniform([-.6,-.6,-3.1],[.6,.6,3.1])).as_quat()
        d.qpos[adr+3:adr+7]=q[[3,0,1,2]]
    d.qpos[env.box_qadr:env.box_qadr+3]=rng.uniform([-.2,-.2,0],[.2,.2,.3])
    d.qvel[:]=rng.normal(0,.2,len(d.qvel));mujoco.mj_forward(env.model,d)
    d.qacc[:]=rng.normal(0,4,len(d.qacc));d.qfrc_actuator[:]=rng.normal(0,2,len(d.qfrc_actuator))
    env.upper_actions[:]=rng.normal(0,.2,env.upper_actions.shape);env.previous_upper[:]=rng.normal(0,.2,env.previous_upper.shape)
    processed=rng.normal(0,.2,(1,2,3));env.command[:]=[.2,-.15,.1,.2] if step%2 else [0,0,0,.2]
    env.previous_zero_command[:]=not bool(step%3);env.previous_contact_pos[:]=rng.normal(0,.3,(1,2,3))
    env.previous_contact_quat[:]=0 if initial else Rotation.random(2,random_state=rng).as_quat()[:,[3,0,1,2]][None]
    env.previous_box_velocity[:]=rng.normal(0,.2,(1,6));env.contact_history[0].clear()
    env.contact_history[0].extend([[0.,.1],[.09,0.],[0.,0.]])
    fake=source_inputs(env,processed);expected={};totals=np.zeros(2);specs={}
    for a,group in enumerate(groups):
        for name,cfg in group.items():
            params=copy.deepcopy(cfg.params)
            if 'asset_cfg' in params:
                params['asset_cfg'].joint_ids=slice(None);params['asset_cfg'].body_ids=slice(None)
            if 'sensor_cfg' in params:params['sensor_cfg'].body_ids=slice(None)
            cfg=cfg.replace(params=params)
            if inspect.isclass(cfg.func):
                fn=cfg.func(cfg,fake)
                # 0/1 축 벡터만 입력과 같은 dtype으로 옮긴다. 함수 본문은 그대로다.
                if hasattr(fn,'_base'):fn._base={k:v.to(dtype=torch.float64) for k,v in fn._base.items()}
                if name=='box_contact_frame_linear_velocity_penalty':fn._target_pos_w=tensor(env.previous_contact_pos[0,a][None])
                if name=='box_contact_frame_angular_velocity_penalty':fn._target_quat_w=tensor(env.previous_contact_quat[0,a][None])
                if name=='zero_velocity_action_penalty':fn._was_zero_velocity=torch.tensor(env.previous_zero_command)
            else:fn=cfg.func
            value=float(fn(fake,**params)[0])*cfg.weight*CONTROL_DT
            expected.setdefault(name,[]).append(value);totals[a]+=value
            if a==0:specs[name]={'function':cfg.func.__name__,'weight':cfg.weight}
    actual,terms=env.rewards(processed)
    errors={k:abs(float(np.mean(v))-terms[k]) for k,v in expected.items()}
    return {'step':step,'seconds':step*CONTROL_DT,'initial_history':initial,
        'max_weighted_term_error':max(errors.values()),'term_errors':errors,
        'max_agent_total_error':float(np.max(np.abs(totals-actual[0]))),
        'passed':bool(max(errors.values())<1e-10 and np.max(np.abs(totals-actual[0]))<1e-6)},specs


def main():
    groups,hashes=released_reference();env=MuJoCoVectorEnv(low_noise=False);rng=np.random.default_rng(42)
    try:
        rows=[]
        for step in [1,99,100,101,199,200,201,250,749]:
            row,specs=compare_case(env,groups,step,rng,initial=step==1);rows.append(row)
    finally:env.close()
    result={'passed':all(r['passed'] for r in rows),'cases':rows,'source_terms':specs,
        'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'config_sha256':hashes,
        'pinned_math_sha256':hashlib.sha256(MATH.read_bytes()).hexdigest(),
        'implementation_sha256':hashlib.sha256((ROOT/'decplm_mujoco/env.py').read_bytes()).hexdigest(),
        'paper_reproduced':False,
        'scope':'공개 2로봇 finetune27항·두 agent 합계·원본 함수/설정·초기 이력·시간 경계의 동일 입력 대조. 원본 Isaac Lab 런타임·물리 센서·정책 변형·논문 성능 동등성은 포함하지 않는다.'}
    atomic_json(OUTPUTS/'reproduction/finetune_rewards/result.json',result)
    print(json.dumps({'passed':result['passed'],'cases':[{k:v for k,v in r.items() if k!='term_errors'} for r in rows]},ensure_ascii=False))
    if not result['passed']:raise RuntimeError('원본 finetune27항 대조 실패')


if __name__=='__main__':main()
