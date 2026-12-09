"""공개 보상 함수·실제 상속 설정과 전체27항의 회귀를 검사한다."""
import numpy as np
import pytest
from decplm_mujoco.env import MuJoCoVectorEnv
from decplm_mujoco.experiments.audit_finetune_rewards import MATH,released_reference,compare_case

pytestmark=pytest.mark.skipif(not MATH.is_file(),reason='pinned Isaac Lab math.py 원본이 필요한 소스 대조 검사')


def test_all_released_finetune_rewards_at_initial_and_curriculum_boundaries():
    groups,_=released_reference();env=MuJoCoVectorEnv(low_noise=False)
    try:
        assert len(groups[0])==len(groups[1])==27
        assert groups[0]['position_tracking_fine_grained'].weight==.25
        assert groups[0]['zero_velocity_action_penalty'].weight==-2.
        assert groups[1]['box_contact_frame_height_tracking'].params['asset_cfg'].name=='box'
        rng=np.random.default_rng(42)
        for step in [1,99,100,101,199,200,201,250,749]:
            row,_=compare_case(env,groups,step,rng,initial=step==1)
            assert row['passed'],row
    finally:env.close()


def test_source_comparison_rejects_changed_height_reward_weight():
    groups,_=released_reference();env=MuJoCoVectorEnv(low_noise=False)
    try:
        for group in groups:group['box_contact_frame_height_tracking'].weight*=2
        row,_=compare_case(env,groups,250,np.random.default_rng(42))
        assert not row['passed']
        assert row['term_errors']['box_contact_frame_height_tracking']>1e-4
    finally:env.close()
