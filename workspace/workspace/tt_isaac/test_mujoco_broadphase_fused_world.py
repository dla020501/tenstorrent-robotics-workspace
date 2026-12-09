from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from tt_isaac.decplm_world import Program
from tt_isaac.mujoco_broadphase_fused_world import BroadphaseProgram


def program(monkeypatch,invalid):
    p=object.__new__(BroadphaseProgram)
    p.fixed_slots_ready=True;p.check_status=True;p.flag=object()
    p.utils=SimpleNamespace(get_scalar_from_tensor=Mock(return_value=invalid))
    output=[object(),object()]
    monkeypatch.setattr(Program,'__call__',lambda self,values:output)
    return p,output


def test_invalid_device_geometry_cannot_supply_dispatch_flags(monkeypatch):
    p,_=program(monkeypatch,1)
    with pytest.raises(FloatingPointError):p([object(),object()])
    p.utils.get_scalar_from_tensor.assert_called_once_with(p.flag)


def test_valid_replay_preserves_both_device_flag_arrays(monkeypatch):
    p,output=program(monkeypatch,0)
    assert p([object(),object()]) is output
    p.utils.get_scalar_from_tensor.assert_called_once_with(p.flag)


def test_missing_geometry_rejected_before_replay(monkeypatch):
    p,_=program(monkeypatch,0)
    with pytest.raises(ValueError):p([object()])
    p.utils.get_scalar_from_tensor.assert_not_called()
