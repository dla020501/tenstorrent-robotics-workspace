"""배포 보상의 실제 메서드와 독립 SciPy 프레임 연산으로 NumPy 이식을 대조한다."""
import ast
from itertools import product
from types import SimpleNamespace as NS
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from decplm_mujoco.constellation import contact_score,cube_points,guided_velocity_score,line_points,point_set_mse
from decplm_mujoco.paths import ROOT


def tensor(x):return torch.tensor(x,dtype=torch.float64)


def rotation(q):return Rotation.from_quat(np.asarray(q).reshape(-1,4)[:,[1,2,3,0]])


def rotate_inverse(q,v):
    result=rotation(q).inv().apply(np.asarray(v).reshape(-1,3)).reshape(v.shape)
    return tensor(result)


def subtract(t01,q01,t02,q02):
    relative=(rotation(q01).inv()*rotation(q02)).as_quat()[:,[3,0,1,2]].reshape(q01.shape)
    return rotate_inverse(q01,t02-t01),tensor(relative)


def source_classes():
    path=ROOT/'drail_extensions/drail_extensions/research_bikram/mdp/rewards.py'
    classes=[n for n in ast.parse(path.read_text()).body if isinstance(n,ast.ClassDef) and n.name in ('frame_keypoint_reward_tanh','frame_keypoint_velocity_reward')]
    future=ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)
    scope={'torch':torch,'ManagerTermBase':object,
           'math_utils':NS(subtract_frame_transforms=subtract),
           'bikram_math_utils':NS(rigid_body_twist_transform=lambda v,w,t,q:(rotate_inverse(q,v+torch.cross(w,t,dim=-1)),rotate_inverse(q,w)))}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future,*classes],type_ignores=[])),str(path),'exec'),scope)
    return scope


class SourcePoints:
    def __init__(self,points):self.points=points
    def get_keypoints(self,pos_w,quat_w):
        r=rotation(quat_w).as_matrix();n=len(pos_w)
        points=np.asarray(pos_w)[:,None,:]+np.einsum('nij,mj->nmi',r,self.points)
        quats=np.repeat(np.asarray(quat_w)[:,None,:],len(self.points),axis=1)
        return tensor(points),tensor(quats)


def test_contact_kernel_matches_actual_released_method_and_ignores_roll_about_normal():
    src=source_classes()['frame_keypoint_reward_tanh'];value=object.__new__(src)
    p=tensor([[.1,.2,.3],[-.1,.3,.4]])
    q=tensor(Rotation.from_euler('xyz',[[.2,.3,.4],[-.1,.5,-.6]]).as_quat()[:,[3,0,1,2]])
    target=p+tensor([[.1,0,0],[0,.1,0]])
    value._frame=NS(data=NS(source_pos_w=p,source_quat_w=q,target_pos_w=target[:,None],target_quat_w=q[:,None]))
    value._target_frame_idx=0;value._keypoint_gen=SourcePoints(line_points(1.,5))
    actual=value(None,None,None,std=.2)
    expected=[contact_score(p[i],q[i],target[i],q[i]) for i in range(2)]
    np.testing.assert_allclose(actual,expected,atol=1e-12)
    assert contact_score([0,0,0],[1,0,0,0],[0,0,0],[np.sqrt(.5),np.sqrt(.5),0,0])==1.


def test_velocity_constellation_matches_released_frame_math_in_three_dimensions():
    source=source_classes()['frame_keypoint_velocity_reward'];value=object.__new__(source)
    pp=tensor([[.1,-.2,.3],[.2,.3,.1]]);bp=tensor([[-.6,.1,.4],[.7,.05,.4]])
    pq=tensor(Rotation.from_euler('xyz',[[.1,.2,.3],[-.1,.3,-.2]]).as_quat()[:,[3,0,1,2]])
    bq=tensor(Rotation.from_euler('xyz',[[.2,.1,.5],[-.3,.2,2.9]]).as_quat()[:,[3,0,1,2]])
    v=tensor([[.1,-.05,.3],[-.1,.15,-.2]]);w=tensor([[.03,.04,.2],[.1,.05,-.1]])
    cmd=tensor([[.2,-.1,.15,.2],[-.1,.2,-.2,.3]])
    value._source_frame=NS(data=NS(root_pos_w=pp,root_quat_w=pq))
    value._target_frame=NS(data=NS(root_pos_w=bp,root_quat_w=bq,root_lin_vel_b=v,root_ang_vel_b=w))
    value._keypoint_gen=SourcePoints(cube_points(.2,3))
    for name in ['_source_lin_vel','_source_ang_vel','_target_lin_vel','_target_ang_vel']:setattr(value,name,torch.zeros((2,3),dtype=torch.float64))
    env=NS(command_manager=NS(get_command=lambda name:cmd))
    actual=value(env,None,None,'box_command',num_points=3,std=.3)
    expected=[guided_velocity_score(pp[i],pq[i],cmd[i],bp[i],bq[i],v[i],w[i]) for i in range(2)]
    np.testing.assert_allclose(actual,expected,atol=1e-12)


def test_paper_mse_definition_and_full_span_are_distinct_from_released_geometry():
    paper=line_points(.5,5);q=[np.sqrt(.5),0,np.sqrt(.5),0]
    score=contact_score([0,0,0],[1,0,0,0],[0,0,0],q,span=.5,mode='paper_negative_mse')
    assert abs(score+.0625)<1e-12
    np.testing.assert_array_equal(point_set_mse(paper,paper),0.)
    assert np.ptp(line_points(1.,5)[:,0])==2*np.ptp(paper[:,0])
    assert np.linalg.norm(cube_points(.2,3)[0]-cube_points(.2,3)[1])==.2


def test_released_keypoint_generator_really_treats_extent_as_half_width():
    path=ROOT/'drail_extensions/drail_extensions/research_bikram/mdp/rewards_helper.py'
    cls=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='keypoint_generator')
    future=ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)
    scope={'torch':torch,'product':product,'math_utils':NS(sample_uniform=lambda lo,hi,shape,device:lo.expand(shape))}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future,cls],type_ignores=[])),str(path),'exec'),scope)
    generator=scope['keypoint_generator']({'x':(.5,.5),'y':(0.,0.),'z':(0.,0.)},'line',5,1,'cpu')
    np.testing.assert_allclose(generator._kp_local.numpy()[0],line_points(1.,5))
