import copy
from pathlib import Path
import pytest
from tt_isaac.storage import ROOT
from tt_isaac import mujoco_batch_fused_status as module
BASE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive'


def test_bit_exact_fusion_does_not_claim_cpu_speedup():
    s=module.status(BASE)
    assert s['component_verified'] and s['component_environments']==36 and s['full_force_rows']==37521
    assert s['trajectory_verified'] and s['bit_exact_previous'] and s['steps']==64 and s['captured_programs']==10
    assert s['measurement_verified'] and s['npu_time_reduction_fraction']>0
    assert not s['cpu_speedup_verified'] and not s['complete_batched_physics_verified']


@pytest.mark.parametrize('change',['component-exact','component-source','force-rows','trajectory-exact','trace-count','trace-source','trial','ratio','speedup','accuracy'])
def test_incomplete_or_changed_evidence_rejected(monkeypatch,change):
    original=module.read_json
    def altered(path,*args):
        a=copy.deepcopy(original(path,*args))
        if Path(path)==BASE/'batch-newton-fused-v1/audit.json':
            if change=='component-exact':a['all_outputs_bit_exact']=False
            if change=='component-source':a['sources_sha256'][str(BASE/'batch-newton-fused-v1/native.json')]='bad'
            if change=='force-rows':a['full_force_rows']=228
        if Path(path)==BASE/'batch-world-v1/fused-proof.json':
            if change=='trajectory-exact':a['bit_exact_original_traces']=False
            if change=='trace-count':a['trace_replays'][7]=0
            if change=='trace-source':a['sources_sha256'][str(BASE/'batch-world-v1/fused.json')]='bad'
        if Path(path)==BASE/'batch-world-fused-timing-v1/audit.json':
            if change=='ratio':a['cpu_speedup_ratio']=2.
            if change=='speedup':a['cpu_speedup_verified']=True
            if change=='accuracy':a['maximum_qvel_error']=.002
        if Path(path)==BASE/'batch-world-fused-timing-v1/native.json' and change=='trial':a['records'].pop()
        return a
    monkeypatch.setattr(module,'read_json',altered)
    assert not module.status(BASE)['measurement_verified']
