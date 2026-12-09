import numpy as np
from decplm_mujoco.env import MuJoCoVectorEnv
from decplm_mujoco.experiments.audit_finetune_reward_frames import cases


def test_reward_frames_match_actual_released_classes_at_tilt_and_reset():
    env=MuJoCoVectorEnv(low_noise=False)
    try:rows=cases(env)
    finally:env.close()
    assert {r['case'] for r in rows}=={'first_step','tilted_base','base_only_rotation'}
    assert all(r['max_weighted_abs_error']<1e-12 for r in rows)
    assert rows[0]['port']['box_contact_frame_angular_velocity_penalty']==0.
    assert rows[1]['port']['outside_distance_timed_penalty']<0.
    assert rows[2]['port']['box_contact_frame_angular_velocity_penalty']==0.


def test_partial_reset_clears_only_selected_reward_history():
    env=MuJoCoVectorEnv(2,low_noise=False)
    try:
        env.previous_contact_quat[:]=[0.,0.,0.,1.]
        env.previous_contact_pos[:]=3.
        env.reset([0])
        np.testing.assert_array_equal(env.previous_contact_quat[0],np.zeros((2,4)))
        np.testing.assert_array_equal(env.previous_contact_quat[1],[[0.,0.,0.,1.]]*2)
        assert np.all(env.previous_contact_pos[0]==0) and np.all(env.previous_contact_pos[1]==3.)
    finally:env.close()
