from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from tt_isaac.mujoco_preconstraint_world import SelectedSystem


def fixture(flag=0,forced=False):
    values=[object(),object()]
    original=SimpleNamespace(contract={'groups':['g0'],'input_leaves':[1,2]},constraints=Mock(return_value=('full-J','full-D','full-target')))
    world=SimpleNamespace(force_original_newton=forced,selector=SimpleNamespace(select=Mock(return_value=('map','count',flag))),
        get=Mock(return_value='distance'),utils=SimpleNamespace(get_scalar_from_tensor=lambda x:x),
        program_calls=0,pre_fallbacks=0,pre_selected=False,state={1:values[0],2:values[1]},pre_constraints=Mock(return_value=('J','D','target')))
    return SelectedSystem(world,original),world,original,values


def test_overflow_uses_original_arrays_and_never_compact_graph():
    system,world,original,_=fixture(flag=1)
    assert system.constraints(world,['g0'])==('full-J','full-D','full-target')
    original.constraints.assert_called_once_with(world,['g0'])
    world.pre_constraints.assert_not_called()
    assert world.pre_fallbacks==1 and not world.pre_selected


def test_forced_baseline_skips_selector():
    system,world,original,_=fixture(forced=True)
    system.constraints(world,['g0']);world.selector.select.assert_not_called()
    original.constraints.assert_called_once()


def test_selected_graph_uses_device_mapping_and_original_live_inputs():
    system,world,original,values=fixture()
    system.constraints(world,['g0'])
    world.pre_constraints.assert_called_once_with([*values,'map','count'])
    original.constraints.assert_not_called();assert world.pre_selected


def test_unknown_group_is_not_dropped():
    system,world,original,_=fixture()
    with pytest.raises(ValueError):system.constraints(world,['missing'])
    world.selector.select.assert_not_called();original.constraints.assert_not_called()
