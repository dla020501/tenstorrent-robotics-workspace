from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import copy
import pytest
from tt_isaac.storage import ROOT
from tt_isaac import mujoco_batch_contact_solver_status as module
from tt_isaac.mujoco_batch_contact_solver_v2 import BatchContactSolver
BASE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive'


def test_live_pipeline_credit_is_not_full_batch_step_or_fallback():
    s=module.status(BASE)
    assert s['material_verified'] and s['material_environments']==180
    assert s['live_contact_solver_verified'] and s['environments']==36 and s['full_force_rows']==37521
    assert not s['full_fallback_verified'] and not s['complete_batched_physics_verified'] and not s['cpu_speedup_verified']


@pytest.mark.parametrize('change',['force-restoration','budget','missing-batch','duplicate-case','isolation','recovery','source'])
def test_changed_or_incomplete_live_pipeline_evidence_rejected(monkeypatch,change):
    original=module.read_json
    def altered(path,*args):
        v=copy.deepcopy(original(path,*args))
        if Path(path)==BASE/'batch-contact-solver-v1/audit.json':
            if change=='force-restoration':v['device_full_force_restoration_verified']=False
            if change=='budget':v['original_c_budget_preserved']=False
            if change=='missing-batch':v['batches'].pop()
            if change=='duplicate-case':v['batches'][-1]['cases']=[0,0,0,0]
            if change=='source':v['sources_sha256'][str(BASE/'batch-contact-solver-v1/native-v2.json')]='bad'
        if Path(path)==BASE/'batch-material-v1/audit.json':
            if change=='isolation':v['error_isolation_verified']=False
            if change=='recovery':v['recovery_verified']=False
        return v
    monkeypatch.setattr(module,'read_json',altered);assert not module.status(BASE)['live_contact_solver_verified']


def test_fallback_requirement_stops_before_compact_solve():
    solver=object.__new__(BatchContactSolver)
    solver.arguments=Mock(return_value=[]);solver.contacts=SimpleNamespace(status='status');solver.flag=Mock(return_value='flags')
    solver.utils=SimpleNamespace(get_control_flags=Mock(return_value=[0,1,0,1]))
    solver.material=SimpleNamespace(gather=Mock());solver.constraints=Mock()
    with pytest.raises(ValueError,match=r'environments \[1, 3\]'):solver.solve([],[])
    solver.material.gather.assert_not_called();solver.constraints.assert_not_called()
