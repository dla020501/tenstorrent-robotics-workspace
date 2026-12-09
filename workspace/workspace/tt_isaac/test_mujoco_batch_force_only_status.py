import copy
from pathlib import Path
import pytest
from tt_isaac.storage import ROOT
from tt_isaac import mujoco_batch_force_only_status as module
BASE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive'


def test_removed_unused_work_preserves_physics_without_claiming_cpu_speedup():
    s=module.status(BASE)
    assert s['component_verified'] and s['component_environments']==16 and s['force_dofs']==54 and s['bit_exact_force']
    assert s['trajectory_verified'] and s['bit_exact_previous_states'] and s['steps']==64 and s['captured_programs']==10
    assert s['measurement_verified'] and not s['cpu_speedup_verified'] and not s['complete_batched_physics_verified']


@pytest.mark.parametrize('change',['component-exact','component-source','input','trajectory-exact','trace-count','trial','ratio','speedup','accuracy'])
def test_changed_or_incomplete_evidence_rejected(monkeypatch,change):
    original=module.read_json
    def altered(path,*args):
        a=copy.deepcopy(original(path,*args))
        if Path(path)==BASE/'batch-force-only-v1/audit.json':
            if change=='component-exact':a['bit_exact_force']=False
            if change=='component-source':a['sources_sha256'][str(BASE/'batch-force-only-v1/native.json')]='bad'
            if change=='input':a['input_selection'].append(5)
        if Path(path)==BASE/'batch-world-v1/force_only-proof.json':
            if change=='trajectory-exact':a['bit_exact_previous_states']=False
            if change=='trace-count':a['trace_replays'][7]=0
        if Path(path)==BASE/'batch-world-force-only-timing-v1/audit.json':
            if change=='ratio':a['cpu_speedup_ratio']=2.
            if change=='speedup':a['cpu_speedup_verified']=True
            if change=='accuracy':a['maximum_qvel_error']=.002
        if Path(path)==BASE/'batch-world-force-only-timing-v1/native.json' and change=='trial':a['records'].pop()
        return a
    monkeypatch.setattr(module,'read_json',altered)
    assert not module.status(BASE)['measurement_verified']
