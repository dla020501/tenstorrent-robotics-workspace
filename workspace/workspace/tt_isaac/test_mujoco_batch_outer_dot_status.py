import copy
from pathlib import Path
import pytest
from tt_isaac.storage import ROOT
from tt_isaac import mujoco_batch_outer_dot_status as module
BASE=ROOT/'outputs/tt_isaac/source_nominal/decplm/mujoco-adaptive'


def test_bit_exact_fusion_does_not_claim_cpu_speedup():
    s=module.status(BASE)
    assert s['outer_dot_verified'] and s['outer_dot_cases']==16 and s['outer_dot_graph_verified'] and s['outer_dot_replacements']==2
    assert s['constraint_graph_verified'] and s['constraint_reductions']==3
    assert s['parallel_direction_verified'] and s['direction_systems']==320 and s['direction_timing_verified']
    assert s['packing_verified'] and s['packing_environments']==21 and all(s['failed_packing_attempts'])
    assert s['graph_verified'] and s['reductions']==81
    assert s['kernel_verified'] and s['kernel_cases']==32 and s['boundary_cases']==24 and s['first_failed_attempt']
    assert s['component_verified'] and s['component_environments']==36 and s['full_force_rows']==37521
    assert s['trajectory_verified'] and s['bit_exact_previous'] and s['steps']==64 and s['captured_programs']==10
    assert s['measurement_verified'] and s['npu_time_reduction_fraction'] is not None
    assert not s['cpu_speedup_verified'] and not s['complete_batched_physics_verified']


@pytest.mark.parametrize('change',['outer-exact','outer-output','constraint-count','constraint-output','direction-exact','direction-trace','pack-count','pack-bits','graph-count','graph-source','kernel-exact','boundary-source','component-exact','component-source','force-rows','trajectory-exact','trace-count','trace-source','trial','ratio','speedup','accuracy'])
def test_incomplete_or_changed_evidence_rejected(monkeypatch,change):
    original=module.read_json
    def altered(path,*args):
        a=copy.deepcopy(original(path,*args))
        if Path(path)==BASE/'outer-dot-v2/audit.json' and change=='outer-exact':a['records'][0]['bit_exact']=False
        if Path(path)==BASE/'batch-newton-outer-dot-v1/export.json' and change=='outer-output':a['outputs_sha256'][str(BASE/'batch-newton-outer-dot-v1/linear/codegen/graph_0/main.py')]='bad'
        if Path(path)==BASE/'constraint-exact-v1/export.json':
            if change=='constraint-count':a['replacements'].pop()
            if change=='constraint-output':a['outputs_sha256'][str(BASE/'constraint-exact-v1/codegen/graph_0/main.py')]='bad'
        if Path(path)==BASE/'parallel-newton-direction-v1/audit.json' and change=='direction-exact':a['bit_exact_previous']=False
        if Path(path)==BASE/'parallel-newton-direction-v1/timing.json' and change=='direction-trace':a['trace_allocation_tracking']=False
        if Path(path)==BASE/'collision-parallel-v3/audit.json':
            if change=='pack-count':a['environments']=4
            if change=='pack-bits':a['records'][0]['bit_exact']=False
        if Path(path)==BASE/'articulated-exact-v1/audit.json':
            if change=='graph-count':a['reductions']=80
            if change=='graph-source':a['sources_sha256'][str(BASE/'articulated-exact-v1/export.json')]='bad'
        if Path(path)==BASE/'exact-sfpu-reduce-v2/audit.json' and change=='kernel-exact':a['records'][0]['bit_exact']=False
        if Path(path)==BASE/'exact-sfpu-reduce-v2/boundary-audit.json' and change=='boundary-source':a['sources_sha256'][str(BASE/'exact-sfpu-reduce-v2/boundary.json')]='bad'
        if Path(path)==BASE/'batch-newton-outer-dot-v1/audit.json':
            if change=='component-exact':a['all_outputs_bit_exact']=False
            if change=='component-source':a['sources_sha256'][str(BASE/'batch-newton-exact-linear-v1/native.json')]='bad'
            if change=='force-rows':a['full_force_rows']=228
        if Path(path)==BASE/'batch-world-v1/outer_dot-proof.json':
            if change=='trajectory-exact':a['bit_exact_previous_states']=False
            if change=='trace-count':a['trace_replays'][7]=0
            if change=='trace-source':a['sources_sha256'][str(BASE/'batch-world-v1/exact_linear.json')]='bad'
        if Path(path)==BASE/'batch-world-outer-dot-timing-v1/audit.json':
            if change=='ratio':a['cpu_speedup_ratio']=2.
            if change=='speedup':a['cpu_speedup_verified']=True
            if change=='accuracy':a['maximum_qvel_error']=.002
        if Path(path)==BASE/'batch-world-outer-dot-timing-v1/native.json' and change=='trial':a['records'].pop()
        return a
    monkeypatch.setattr(module,'read_json',altered)
    assert not module.status(BASE)['measurement_verified']
