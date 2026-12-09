from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from tt_isaac.mujoco_preconstraint_gather_world import SelectedSystem


def fixture(flag=0,gather_flag=0,forced=False):
    original=SimpleNamespace(contract={'groups':['g0']},constraints=Mock(return_value=('full-J','full-D','full-target')))
    world=SimpleNamespace(force_original_newton=forced,selector=SimpleNamespace(select=Mock(return_value=('map','count',flag))),get=Mock(return_value='distance'),utils=SimpleNamespace(get_scalar_from_tensor=lambda x:x),program_calls=0,pre_fallbacks=0,pre_selected=False,selected_arguments=Mock(return_value=['device-arguments']),gather_flag=gather_flag,pre_constraints=Mock(return_value=('J','D','target')))
    return SelectedSystem(world,original),world,original


def test_overflow_preserves_full_fallback():
    system,world,original=fixture(flag=1)
    assert system.constraints(world,['g0'])==('full-J','full-D','full-target')
    original.constraints.assert_called_once_with(world,['g0'])
    world.selected_arguments.assert_not_called();world.pre_constraints.assert_not_called()
    assert world.pre_fallbacks==1 and not world.pre_selected


def test_invalid_gather_never_enters_constraint_graph():
    system,world,original=fixture(gather_flag=1)
    with pytest.raises(FloatingPointError):system.constraints(world,['g0'])
    world.pre_constraints.assert_not_called();assert not world.pre_selected


def test_forced_baseline_skips_selection_and_gather():
    system,world,original=fixture(forced=True)
    system.constraints(world,['g0']);world.selector.select.assert_not_called();world.selected_arguments.assert_not_called()
    original.constraints.assert_called_once()


def test_unknown_group_rejected_before_selection():
    system,world,original=fixture()
    with pytest.raises(ValueError):system.constraints(world,['unknown'])
    world.selector.select.assert_not_called()
