"""Runtime metadata completeness must not alter the verified physical methods."""
from types import SimpleNamespace
import pytest

from .mujoco_nativeccd_runtime_world import MujocoNativeCCDRuntimeWorld,VerifiedGroundWorld


def test_metadata_adapter_inherits_all_verified_physics_and_trace_methods():
    for name in ('step','reset','prepare_traces','capture_programs','prepare_contact_assembly','solve_standard'):
        assert getattr(MujocoNativeCCDRuntimeWorld,name) is getattr(VerifiedGroundWorld,name)


@pytest.mark.parametrize('fail',[False,True])
def test_temporary_metadata_view_restores_exact_physical_contract(monkeypatch,fail):
    original=dict(indices=list(range(70)),limit_rows=36,constraint_rows=246)
    world=object.__new__(MujocoNativeCCDRuntimeWorld);world.compact=SimpleNamespace(contract=original)
    def collect(self):
        assert self.compact.contract['contact_slots']==70
        assert self.compact.contract['constraint_rows']==246
        if fail:raise RuntimeError('observer failed')
        return dict(solver_contact_slots=self.compact.contract['contact_slots'])
    monkeypatch.setattr(VerifiedGroundWorld,'runtime_metadata',collect)
    if fail:
        with pytest.raises(RuntimeError,match='observer failed'):world.runtime_metadata()
    else:assert world.runtime_metadata()['solver_contact_slots']==70
    assert world.compact.contract is original and 'contact_slots' not in original


def test_inconsistent_metadata_cannot_report_a_smaller_physical_layout():
    world=object.__new__(MujocoNativeCCDRuntimeWorld)
    world.compact=SimpleNamespace(contract=dict(indices=list(range(69)),limit_rows=36,constraint_rows=246))
    with pytest.raises(ValueError,match='actual selected physical rows'):world.runtime_metadata()
