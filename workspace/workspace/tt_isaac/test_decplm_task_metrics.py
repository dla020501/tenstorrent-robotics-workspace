"""A rotated payload resting on the floor must never count as lifted."""
import itertools
import numpy as np
from .decplm_task_metrics import box_metrics,restore_success,SUCCESS_CONTRACT


def test_sideways_box_root_height_is_not_lift_and_center_excludes_rotation_offset():
    half=np.array([.2667,.1905,.35]);origin=np.array([0.,0.,.1905])
    rotation=np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
    center=origin+rotation@np.array([0.,0.,.35])
    result=box_metrics(center,rotation,half,origin)
    assert result['box_origin_height']>.08
    assert abs(result['box_bottom_height'])<1e-12
    np.testing.assert_allclose(result['box_xy'],[0.,-.35])
    np.testing.assert_array_equal(result['box_origin_xy'],[0.,0.])


def test_bottom_matches_all_eight_world_corners_at_arbitrary_rotations():
    rng=np.random.default_rng(230);half=np.array([.2667,.1905,.35])
    corners=np.array(list(itertools.product((-1,1),repeat=3)))*half
    for _ in range(20):
        rotation,_=np.linalg.qr(rng.normal(size=(3,3)))
        center=rng.normal(size=3);origin=center-rotation@np.array([0.,0.,.35])
        expected=(corners@rotation.T+center)[:,2].min()
        np.testing.assert_allclose(box_metrics(center,rotation,half,origin)['box_bottom_height'],expected,rtol=0,atol=1e-12)


def test_legacy_resume_keeps_pinch_but_discards_height_timer_and_transport_credit():
    metadata={'origin_xy':[1.,2.],'held_seconds':.6,'success':{
        'pinch_success':True,'lift_success':True,'move_success':True,'task_success':True}}
    origin,held,success,migrated=restore_success(metadata,[.2,.3])
    np.testing.assert_array_equal(origin,[.2,.3]);assert migrated and held==0
    assert success=={'pinch_success':True,'lift_success':False,'move_success':False,'task_success':False}
    metadata['success_contract']=SUCCESS_CONTRACT
    origin,held,success,migrated=restore_success(metadata,[.2,.3])
    np.testing.assert_array_equal(origin,[1.,2.]);assert held==.6 and success['task_success'] and not migrated
