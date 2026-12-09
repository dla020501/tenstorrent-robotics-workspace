from pathlib import Path
import copy
import pytest
from tt_isaac import mujoco_preconstraint_status as module
from tt_isaac.storage import ROOT

FOLDER=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive/preconstraint-pipeline-v1'
WORKER='tt_isaac.mujoco_preconstraint_pipeline_native'


def test_actual_tracked_pipeline_proof():
    status=module.pipeline_status(FOLDER,WORKER)
    assert status['verified'] and status['cases']==33
    assert status['trace_replays']==33 and status['solver_replays']>=33
    assert not status['live']


@pytest.mark.parametrize('change',['tracking','trace','solver','case','boundary','audit','audit_case','hash'])
def test_gate_rejects_incomplete_evidence(monkeypatch,change):
    read=module.read_json
    def altered(path,*args):
        value=copy.deepcopy(read(path,*args))
        if Path(path).name=='native.json':
            if change=='tracking':value['trace_allocation_tracking']=False
            if change=='trace':value['trace_replays']=32
            if change=='solver':value['solver_replays']=0
            if change=='case':value['cases'].pop()
            if change=='boundary':value['boundary_cases'].pop()
            if change=='hash':value['outputs_sha256']['case-0.npz']='bad'
        if Path(path).name=='audit.json':
            if change=='audit':value['passed']=False
            if change=='audit_case':value['cases'].pop()
        return value
    monkeypatch.setattr(module,'read_json',altered)
    assert not module.pipeline_status(FOLDER,WORKER)['verified']
