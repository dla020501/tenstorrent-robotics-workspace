from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from tt_isaac.mujoco_batch_fallback_runtime_v3 import MixedBatchSolver


def fixture(invalid,overflow,geometry):
    solver=object.__new__(MixedBatchSolver)
    contacts=Mock();contacts.selection_status='selection';contacts.status='geometry'
    solver.compact=SimpleNamespace(contacts=contacts);solver.flag_column=Mock(return_value='flags')
    solver.utils=SimpleNamespace(get_control_flags=Mock(side_effect=[invalid,overflow,geometry]))
    return solver


def test_real_overflow_cannot_be_cleared_by_forced_path_flags():
    solver=fixture([0]*4,[0,1,0,0],[0,1,0,0])
    assert solver.routing([0]*7,[0]*4)==[False,True,False,False]


def test_explicit_full_path_only_adds_environments():
    solver=fixture([0]*4,[0,1,0,0],[0,1,0,0])
    assert solver.routing([0]*7,[1,0,0,1])==[True,True,False,True]


def test_nonfinite_distance_is_not_treated_as_capacity_fallback():
    solver=fixture([0,1,0,0],[0,1,0,0],[0,1,0,0])
    with pytest.raises(FloatingPointError,match='Nonfinite'):solver.routing([0]*7)
    assert solver.utils.get_control_flags.call_count==1


def test_invalid_geometry_without_overflow_is_rejected():
    solver=fixture([0]*4,[0]*4,[0,0,1,0])
    with pytest.raises(FloatingPointError,match='geometry'):solver.routing([0]*7)


def test_nonbinary_forced_route_is_rejected():
    solver=fixture([0]*4,[0]*4,[0]*4)
    with pytest.raises(ValueError,match='binary'):solver.routing([0]*7,[0,2,0,0])
