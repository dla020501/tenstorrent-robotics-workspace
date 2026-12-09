"""Independent task evidence must reject false lift and broken continuity."""
import numpy as np
import pytest

from .decplm_trajectory_audit import audit_samples


def samples(heights, forces=None, sideways=False):
    import mujoco
    model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <body name="payload"><freejoint/><geom name="payload_box" type="box"
       size=".2667 .1905 .35" pos="0 0 .35" mass="1"/></body>
      </worldbody></mujoco>''')
    positions=[];rows=[];hold=0
    for i,height in enumerate(heights):
        # Analytic upright bottom = root height, sideways bottom = root-.1905.
        position=np.array([.12,0,height,1,0,0,0],dtype=float)
        if sideways:position[3:]=[2**-.5,2**-.5,0,0]
        force=forces[i] if forces is not None else [1,1]
        bottom=height-.1905 if sideways else height
        hold=hold+1 if min(force)>=.1 and bottom>.08 else 0
        rows.append(dict(control=i+1,simulation_seconds=(i+1)*.02,
                         box_bottom_height=bottom,box_xy=[.12,-.35 if sideways else 0],
                         pad_box_force_newtons=force,lift_hold_seconds=hold*.02,
                         planar_world_command=[.15,0],terminated=False,truncated=False))
        positions.append(position)
    return model,rows,np.array(positions),np.zeros((len(rows),model.nv))


def test_independent_corner_geometry_rejects_root_height_claim():
    model,rows,qpos,qvel=samples([.1905]*25,sideways=True)
    result=audit_samples(model,rows,qpos,qvel,[0,0])
    assert result['passed'] and not result['lift_success']
    assert abs(result['final_lowest_corner_m'])<1e-12
    for row in rows:row['box_bottom_height']=.1905
    result=audit_samples(model,rows,qpos,qvel,[0,0])
    assert not result['passed'] and not result['task_success']


def test_contact_loss_breaks_hold_even_when_high_and_displaced():
    forces=[[1,1]]*24+[[0,1]]+[[1,1]]*24
    model,rows,qpos,qvel=samples([.1]*len(forces),forces)
    result=audit_samples(model,rows,qpos,qvel,[0,0])
    assert result['passed'] and result['maximum_hold_seconds']==.48
    assert not result['lift_success'] and not result['move_success']
    model,rows,qpos,qvel=samples([.1]*25)
    result=audit_samples(model,rows,qpos,qvel,[0,0])
    assert result['passed'] and result['task_success']
    assert result['first_events']['lift_success']['control']==25
    for row in rows:row['planar_world_command']=[-.15,0]
    result=audit_samples(model,rows,qpos,qvel,[0,0])
    assert result['lift_success'] and not result['move_success']


def test_missing_control_and_early_termination_cannot_support_success():
    model,rows,qpos,qvel=samples([.1]*25)
    with pytest.raises(ValueError,match='consecutive'):
        audit_samples(model,rows[1:],qpos[1:],qvel[1:],[0,0])
    rows[4]['terminated']=True
    result=audit_samples(model,rows,qpos,qvel,[0,0])
    assert not result['passed']


def test_earlier_task_achievement_does_not_hide_a_later_drop():
    heights=[.1]*30+[.09,.07,0.]
    forces=[[1,1]]*30+[[0,1],[0,0],[0,0]]
    model,rows,qpos,qvel=samples(heights,forces)
    result=audit_samples(model,rows,qpos,qvel,[0,0])
    assert result['passed'] and result['task_success']
    assert result['maximum_hold_seconds']==.6
    assert not result['final_lift_supported'] and not result['lift_retained_to_episode_end']
    assert result['retention_events']['first_lift_support_loss']['control']==31
    assert result['retention_events']['first_return_below_lift_threshold']['control']==32
    assert result['retention_events']['first_return_to_ground_plane']['control']==33
