"""논문의 point-set 거리와 공개 N-robot 보상의 계산을 분리해 구현한다.

공개 설정의 half-extent와 tanh/L2 보상은 논문의 전체 길이·음의 MSE와 다르다.
어느 쪽을 계산하는지 함수와 메타데이터로 명시하고 동일하다고 주장하지 않는다.
"""
from itertools import product
import numpy as np
from .math_utils import quat_matrix


def line_points(span=.5,count=5):
    points=np.zeros((count,3));points[:,0]=np.linspace(-span/2,span/2,count)
    return points


def cube_points(edge=.1,count=3):
    if not 1<=count<=8:raise ValueError('cube corner 개수는 1–8이어야 합니다.')
    return np.asarray(list(product([-1.,1.],repeat=3))[:count])*edge/2


def world_points(position,quaternion,points):
    return np.asarray(position)+np.asarray(points)@quat_matrix(np.asarray(quaternion)).T


def point_set_mse(source,target):
    delta=np.asarray(source)-np.asarray(target)
    return np.mean(np.sum(delta*delta,axis=-1),axis=-1)


def contact_score(source_position,source_quaternion,target_position,target_quaternion,
                  span=None,count=5,std=.2,mode='released_tanh'):
    if span is None:span=.5 if mode=='paper_negative_mse' else 1.
    points=line_points(span,count)
    a=world_points(source_position,source_quaternion,points);b=world_points(target_position,target_quaternion,points)
    if mode=='paper_negative_mse':return -point_set_mse(a,b)
    if mode!='released_tanh':raise ValueError(mode)
    return 1.-np.tanh(np.mean(np.linalg.norm(a-b,axis=-1))/std)


def guided_velocity_score(payload_position,payload_quaternion,command,base_position,base_quaternion,
                          base_com_velocity_body,base_angular_velocity_body,edge=.2,count=3,std=.3):
    """수정된 배포 함수의 COM alias·선형 xy/각속도 z 선택까지 그대로 계산한다."""
    rp=quat_matrix(np.asarray(payload_quaternion));rb=quat_matrix(np.asarray(base_quaternion))
    local=cube_points(edge,count) if count>1 else np.zeros((1,3))
    points=world_points(base_position,base_quaternion,local)
    v_command=rp@np.array([command[0],command[1],0.]);w_command=rp@np.array([0.,0.,command[2]])
    commanded=v_command+np.cross(w_command,points-np.asarray(payload_position))
    # 배포 코드와 같이 실제 base의 수직 속도·roll/pitch rate는 사용하지 않는다.
    actual_v=rb@np.array([base_com_velocity_body[0],base_com_velocity_body[1],0.])
    actual_w=rb@np.array([0.,0.,base_angular_velocity_body[2]])
    actual=actual_v+np.cross(actual_w,points-np.asarray(base_position))
    linear=(commanded-actual)@rb
    angular=(w_command-actual_w)@rb
    errors=np.column_stack([linear[:,:2],np.full(count,angular[2])])
    return 1.-np.tanh(np.mean(np.linalg.norm(errors,axis=-1))/std)


def reward_spec():
    return {'profile':'finetune_plus_configured_constellation',
            'base':'기존 MuJoCo finetune 27항. 원본 전체 보상 동등성은 미검증.',
            'contact':{'source':'공개 N-robot 설정','points':5,'span_m':1.,'std':.2,'weight':1.,'active_from_s':2.,'kernel':'1-tanh(mean L2/std)'},
            'base_tracking':{'source':'인자 전달 수정 후 공개 N-robot 설정','points':3,'cube_edge_m':.2,'std':.3,'weight':2.,'active_from_s':4.,'kernel':'1-tanh(mean velocity L2/std)'},
            'paper_differences':['논문은 contact span 0.5m와 cube edge 0.1m를 설명합니다. 배포 helper는 half-extent를 사용해 각각 1.0m와 0.2m가 됩니다.',
                                 '논문 point-set 거리는 MSE이고 보상은 음의 거리입니다. 배포 코드는 mean L2와 tanh를 씁니다.',
                                 '논문의 base target 위치를 적분하는 정확한 방식·가중치가 확인되지 않아 이를 배포 계산과 같다고 가정하지 않습니다.'],
            'paper_equivalence_verified':False}


def extra_rewards(env):
    values=np.zeros((env.num_envs,2,2))
    for e,d in enumerate(env.data):
        for a,b in enumerate(env.base_ids):
            contact_pos,contact_quat,_,_=env._frames(e,a);pad=env.pad_ids[a]
            if env.elapsed[e]>=2.:
                # source frame의 Rx(pi)는 normal x를 바꾸지 않아 line constellation에 불변이다.
                values[e,a,0]=contact_score(d.xpos[pad],d.xquat[pad],contact_pos,contact_quat)
            if env.elapsed[e]>=4.:
                velocity=env._velocity(d,b,True)
                values[e,a,1]=2.*guided_velocity_score(d.xpos[env.box_id],d.xquat[env.box_id],env.command[e],
                    d.xpos[b],d.xquat[b],velocity[3:],velocity[:3])
    return values
