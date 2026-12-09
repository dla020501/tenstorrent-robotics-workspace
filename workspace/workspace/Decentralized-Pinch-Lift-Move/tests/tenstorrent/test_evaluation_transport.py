from decplm_mujoco.evaluate import commanded_transport
from decplm_mujoco.web.app import transport_context


def test_stationary_and_opposite_direction_drift_are_not_transport():
    assert not commanded_transport([1.,.4],[0.,0.])
    assert not commanded_transport([-1.,0.],[.2,0.])
    assert not commanded_transport([0.,1.],[.2,0.])
    assert commanded_transport([.11,0.],[.2,0.])
    assert commanded_transport([0.,-.11],[0.,-.2])


def test_legacy_stationary_counter_is_preserved_and_shown_as_drift():
    raw={'transport_events':1,'lift_events':1}
    result=transport_context(raw,stationary=True)
    assert raw=={'transport_events':1,'lift_events':1}
    assert result['transport_events']==1 and result['commanded_transport_events']==0
    assert result['uncommanded_displacement_events']==1
