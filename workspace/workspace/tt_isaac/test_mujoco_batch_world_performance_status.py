import copy
from pathlib import Path
import pytest
from tt_isaac.storage import ROOT
from tt_isaac import mujoco_batch_world_performance_status as module
BASE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive'


def test_measured_batch_performance_is_not_cpu_speedup():
    s=module.status(BASE)
    assert s['trace_verified'] and s['captured_programs']==11 and s['trace_steps']==64
    assert s['measurement_verified'] and s['native_trials']==3 and s['cpu_trials']==6
    assert s['native_environment_steps_per_second']<s['cpu_environment_steps_per_second']['parallel4']
    assert s['previous_trace_failure'] and not s['cpu_speedup_verified'] and not s['complete_batched_physics_verified']


@pytest.mark.parametrize('change',['trace-count','tracking','trace-source','native-trial','cpu-trial','ratio','speedup','accuracy','timing-source'])
def test_incomplete_or_changed_performance_evidence_rejected(monkeypatch,change):
    original=module.read_json
    def altered(path,*args):
        a=copy.deepcopy(original(path,*args))
        if Path(path)==BASE/'batch-world-v1/trace-proof.json':
            if change=='trace-count':a['trace_replays'][0]=0
            if change=='tracking':a['trace_allocation_tracking']=False
            if change=='trace-source':a['sources_sha256'][str(BASE/'batch-world-v1/trace-v2.json')]='bad'
        if Path(path)==BASE/'batch-world-timing-v1/audit.json':
            if change=='ratio':a['cpu_speedup_ratio']=2.
            if change=='speedup':a['cpu_speedup_verified']=True
            if change=='accuracy':a['maximum_qvel_error']=.002
            if change=='timing-source':a['sources_sha256'][str(BASE/'batch-world-timing-v1/native.json')]='bad'
        if Path(path)==BASE/'batch-world-timing-v1/native.json' and change=='native-trial':a['records'].pop()
        if Path(path)==BASE/'batch-world-timing-v1/cpu.json' and change=='cpu-trial':a['records'].pop()
        return a
    monkeypatch.setattr(module,'read_json',altered)
    assert not module.status(BASE)['measurement_verified']


def test_profile_scope_is_diagnostic_only():
    s=module.status(BASE)
    assert s['profile_verified'] and len(s['dominant_phases'])==3
    assert not s['cpu_speedup_verified']
