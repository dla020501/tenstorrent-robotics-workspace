"""공개 원본 함수·좌표계·관측 호출 횟수에 대한 평가 계약을 확인한다."""
import ast
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation
from decplm_mujoco.evaluation_protocol import ActorObservation,CommandSchedule,tracking_summary
from decplm_mujoco.paths import ROOT
from decplm_mujoco.evaluation_batches import aggregate_episodes


def original_quaternion_noise():
    path=ROOT/'drail_extensions/drail_extensions/research_bikram/mdp/noises/quaternion_noise.py'
    fn=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='quaternion_noise_v2')
    for arg in fn.args.args:arg.annotation=None
    fn.returns=None
    def compose(a,b):
        value=(Rotation.from_quat(a.numpy()[:,[1,2,3,0]])*Rotation.from_quat(b.numpy()[:,[1,2,3,0]])).as_quat()[:,[3,0,1,2]]
        return torch.tensor(value,dtype=a.dtype)
    def from_axis(angle,axis):
        return torch.cat([torch.cos(angle[:,None]/2),axis*torch.sin(angle[:,None]/2)],dim=-1)
    scope={'torch':torch,'bikram_math_utils':SimpleNamespace(random_unit_axes=lambda n:torch.tensor([[1.,0.,0.]]).repeat(n,1)),
           'math_utils':SimpleNamespace(normalize=lambda v:v/torch.linalg.norm(v,dim=-1,keepdim=True),quat_from_angle_axis=from_axis,quat_mul=compose)}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),scope)
    return scope['quaternion_noise_v2']


class BoundaryDraws:
    def uniform(self,low,high,size):
        return np.full(size,high if np.isclose(high,np.pi/12) else 0.)
    def normal(self,size):
        axes=np.zeros(size);axes[...,0]=1.;return axes


@pytest.mark.parametrize('profile,operation',[('released_finetune','abs'),('released_nrobot','add')])
def test_quaternion_noise_matches_released_function(profile,operation,monkeypatch):
    clean=np.zeros((1,2,52),dtype=np.float32)
    clean[...,33:37]=[np.sqrt(.5),0.,0.,np.sqrt(.5)]
    modifier=ActorObservation(42,profile);modifier.rng=BoundaryDraws()
    original=original_quaternion_noise()
    monkeypatch.setattr(torch,'rand',lambda n,device=None:torch.ones(n,device=device))
    expected=original(torch.from_numpy(clean[0,:,33:37]),SimpleNamespace(n_min=-np.pi/12,n_max=np.pi/12,operation=operation))
    actual=modifier(clean,0)
    np.testing.assert_allclose(actual[0,:,33:37],expected.numpy(),atol=2e-7)
    np.testing.assert_allclose(np.linalg.norm(actual[...,33:37],axis=-1),1.,atol=1e-7)


def test_reading_same_step_does_not_draw_noise_again_or_change_clean_critic_input():
    clean=np.zeros((1,2,52),np.float32);clean[...,33]=1.;original=clean.copy()
    noise=ActorObservation(42,'released_nrobot')
    first=noise(clean,0);again=noise(clean,0)
    np.testing.assert_array_equal(first,again);np.testing.assert_array_equal(clean,original)
    assert noise.samples==1
    assert not np.array_equal(first,noise(clean,1)) and noise.samples==2
    np.testing.assert_array_equal(first[...,:7],clean[...,:7])
    np.testing.assert_array_equal(first[...,20:24],clean[...,20:24])
    np.testing.assert_array_equal(first[...,43:],clean[...,43:])


def test_pose_mask_holds_raw_pose_after_two_seconds_but_noise_still_updates():
    noise=ActorObservation(42,'released_nrobot','initial_2s')
    clean=np.zeros((1,2,52),np.float32);clean[...,33]=1.;clean[...,30]=.4
    noise(clean,100)
    clean[...,30]=10.
    after=noise(clean,101);later=noise(clean,102)
    assert np.all(np.abs(after[...,30]-.4)<=.15)
    assert not np.array_equal(after[...,30:37],later[...,30:37])


def test_commands_are_paired_across_runs_and_transport_wait_is_explicit():
    a,b=CommandSchedule(42),CommandSchedule(42)
    for time in (0.,.02,4.98,5.,10.,14.):
        x,y=a.at(time),b.at(time);np.testing.assert_array_equal(x,y)
        assert np.all(np.abs(x[:3])<=.4) and .1<=x[3]<=.3
        if time<5:np.testing.assert_array_equal(x[:3],np.zeros(3))
    assert a.events==b.events and len(a.events)>1


def test_tracking_rotates_world_velocity_into_payload_frame():
    rows=[{'time':6.,'box_quaternion_wxyz':[np.sqrt(.5),0,0,np.sqrt(.5)],
           'box_linear_velocity_world':[0,.2,0],'box_angular_velocity_world':[0,0,.1],
           'command':[.2,0,.1,.2],'box_bottom_height':.2}]
    result=tracking_summary(rows)
    assert result['linear_vector_rmse_m_s']<1e-12
    assert result['angular_rmse_rad_s']<1e-12 and result['height_mae_m']==0.
    assert not result['definition_verified_against_paper']


def test_com_velocity_alias_and_root_origin_velocity_are_not_confused():
    rows=[{'time':6.,'box_quaternion_wxyz':[1,0,0,0],
           'box_linear_velocity_world':[0,-.35,0],'box_angular_velocity_world':[1,0,0],
           'command':[0,0,0,.2],'box_bottom_height':.2}]
    result=tracking_summary(rows)
    assert result['linear_vector_rmse_m_s']==pytest.approx(.35)
    np.testing.assert_allclose(rows[0]['box_root_linear_velocity_world'],[0,0,0])


def test_failed_episode_is_in_failure_denominator_even_without_tracking_window():
    row={'time':6.,'box_quaternion_wxyz':[1,0,0,0],'box_linear_velocity_world':[0,0,0],
         'box_angular_velocity_world':[0,0,0],'command':[0,0,0,.2],'box_bottom_height':.2}
    good={'tracking':tracking_summary([row]),'robot_failure':False}
    failed={'tracking':tracking_summary([]),'robot_failure':True}
    report=aggregate_episodes([good,failed],500)
    assert report['completed_episodes']==2 and report['episodes_without_tracking_window']==1
    assert report['robot_failure_percent']==50.
    assert report['payload_threshold_sensitivity'][0]['any_below_percent']==50.
    assert report['mean_episode_metrics']['height_mae_m']['episodes']==1
    assert not report['paper_reproduced']
