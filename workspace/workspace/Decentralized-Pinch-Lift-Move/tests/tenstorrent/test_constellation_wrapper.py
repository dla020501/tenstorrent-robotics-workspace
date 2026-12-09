"""Isaac Lab 없이 실제 배포 wrapper의 인자 전달과 시간 경계를 검증한다."""
import ast
from types import SimpleNamespace
import torch
from decplm_mujoco.paths import ROOT


def load_wrapper(source):
    tree=ast.parse(source)
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='frame_keypoint_velocity_reward_timed')
    class Parent:
        def __call__(self,env,source_frame_cfg,target_frame_cfg,source_command_name,kp_extent_ranges,
                     kp_type='cube',num_points=1,lin_xy_vel_idx=[0,1],ang_z_vel_idx=[2],std=.1,debug_vis=False,debug_vis_args=None):
            self.received={'kp_type':kp_type,'num_points':num_points,'lin_xy_vel_idx':lin_xy_vel_idx,
                           'ang_z_vel_idx':ang_z_vel_idx,'std':std,'debug_vis':debug_vis}
            return torch.ones_like(env.episode_length_buf,dtype=torch.float32)
    scope={'frame_keypoint_velocity_reward':Parent,'torch':torch}
    future=ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)
    module=ast.fix_missing_locations(ast.Module(body=[future,cls],type_ignores=[]))
    exec(compile(module,'released_reward_wrapper','exec'),scope)
    return scope[cls.name]()


def test_released_wrapper_forwards_non_default_constellation_settings():
    path=ROOT/'drail_extensions/drail_extensions/research_bikram/mdp/rewards.py'
    wrapper=load_wrapper(path.read_text())
    env=SimpleNamespace(episode_length_buf=torch.tensor([199,200,500,501]),step_dt=.02)
    actual=wrapper(env,'box','robot','box_command',kp_type='ellipsoid',num_points=3,
                   lin_xy_vel_idx=[1,0],ang_z_vel_idx=[1],std=.3,debug_vis=True,time_range=(4.,10.))
    assert wrapper.received=={'kp_type':'ellipsoid','num_points':3,'lin_xy_vel_idx':[1,0],
                              'ang_z_vel_idx':[1],'std':.3,'debug_vis':True}
    torch.testing.assert_close(actual,torch.tensor([0.,1.,1.,0.]))
