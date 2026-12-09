import numpy as np
import pytest
import torch
from decplm_mujoco.env import MuJoCoVectorEnv
from decplm_mujoco.train import compute_gae


@pytest.fixture(scope='module')
def env():
    value=MuJoCoVectorEnv(1,training=False,low_noise=False,command=[0,0,0,.2])
    yield value
    value.close()


def test_contact_frames_use_box_bottom_and_full_robot_base_frame(env):
    actor,critic=env.reset()
    # Source root is box bottom, contact z=.3, base z=.4 and gap=.4.
    np.testing.assert_allclose(actor[0,:,30:33],[[.4,0,-.1],[.4,0,-.1]],atol=1e-6)
    np.testing.assert_allclose(actor[0,:,33:37],[[1,0,0,0],[1,0,0,0]],atol=1e-6)
    np.testing.assert_allclose(actor[0,:,20:24],[[0,0,0,.5],[0,0,0,.5]],atol=1e-6)
    assert env.data[0].xpos[env.box_id,2]==0


def test_actor_is_decentralized_critic_observes_both_robots(env):
    before,critic_before=env.reset()
    env.data[0].qpos[env.arm_qadr[1][1]]+=.2
    import mujoco
    mujoco.mj_forward(env.model,env.data[0])
    after,critic_after=env.observations()
    np.testing.assert_array_equal(before[0,0],after[0,0])
    assert not np.array_equal(before[0,1],after[0,1])
    np.testing.assert_array_equal(critic_after[0,0],critic_after[0,1])
    np.testing.assert_array_equal(critic_after[0,0,:52],after[0,0])
    np.testing.assert_array_equal(critic_after[0,0,52:],after[0,1])
    assert not np.array_equal(critic_before,critic_after)


def test_timeout_is_exact_control_step_count():
    env=MuJoCoVectorEnv(1,training=False,low_noise=False,episode_seconds=.04,command=[0,0,0,.2])
    lower=lambda obs:np.zeros((2,12))
    try:
        first=env.step(np.zeros((1,2,9)),lower)
        second=env.step(np.zeros((1,2,9)),lower)
        assert not first[4][0]
        assert second[4][0]
        assert second[2].shape==(1,2)
        assert np.isfinite(second[2]).all()
    finally:env.close()


def test_arm_target_clip_is_separate_from_physical_joint_limit():
    import mujoco
    value=MuJoCoVectorEnv(low_noise=False,command=[0,0,0,.2])
    try:
        joint=value.model.joint('robot0/arm_6_joint').id;actuator=value.arm_ctrl[0][5];d=value.data[0]
        assert value.model.jnt_range[joint,0]==pytest.approx(-1.217259,abs=1e-6)
        assert value.model.actuator_ctrlrange[actuator,0]==pytest.approx(-2.35)
        d.qpos[value.arm_qadr[0][5]]=value.model.jnt_range[joint,0]
        d.qvel[:]=0.;d.ctrl[actuator]=-2.35;mujoco.mj_forward(value.model,d)
        assert d.actuator_force[actuator]==pytest.approx(-9.8)
    finally:value.close()


def test_timeout_bootstrap_and_terminal_do_not_cross_episode_boundaries():
    rewards=torch.tensor([[2.,2.],[4.,4.]])
    values=torch.tensor([[1.,1.],[2.,2.]])
    next_values=torch.tensor([[999.,10.],[100.,100.]])
    terminated=torch.tensor([[True,False],[True,True]])
    dones=torch.ones(2,2,dtype=torch.bool)
    advantages,returns=compute_gae(rewards,values,next_values,terminated,dones,gamma=.5,lam=.25)
    # 원본 RSL-RL은 timeout reward에 현재 V=1의 gamma 배를 더한다.
    torch.testing.assert_close(advantages,torch.tensor([[1.,1.5],[2.,2.]]))
    torch.testing.assert_close(returns,torch.tensor([[2.,2.5],[4.,4.]]))


@pytest.mark.parametrize('friction',[.5,1.])
def test_actual_foot_ground_contacts_use_robot_friction(friction):
    import mujoco
    value=MuJoCoVectorEnv(body_friction=friction)
    try:
        # 발을 실제 바닥에 닿게 내려 XML 값이 아닌 엔진의 접촉 재질을 검사한다.
        for adr in value.base_qadr:value.data[0].qpos[adr+2]=.25
        mujoco.mj_forward(value.model,value.data[0])
        contacts=[c for c in value.data[0].contact if 'foot' in value.model.geom(int(c.geom2)).name]
        assert len(contacts)==8
        assert all(float(c.friction[0])==pytest.approx(friction) for c in contacts)
    finally:value.close()


def test_self_collision_switch_keeps_other_robot_and_payload_collisions():
    for enabled in [False,True]:
        value=MuJoCoVectorEnv(self_collisions=enabled)
        try:
            m=value.model
            for a in range(2):
                ids=[i for i in range(m.ngeom) if m.geom(i).name.startswith(f'robot{a}/') and m.geom_contype[i]]
                own_bit=2 if a==0 else 4;other_bit=4 if a==0 else 2
                assert len(ids)>0
                assert all(bool(m.geom_conaffinity[i]&own_bit)==enabled for i in ids)
                assert all(m.geom_conaffinity[i]&other_bit and m.geom_conaffinity[i]&1 for i in ids)
        finally:value.close()
