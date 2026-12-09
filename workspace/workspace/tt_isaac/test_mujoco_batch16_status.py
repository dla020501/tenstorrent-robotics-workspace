from copy import deepcopy
import pytest
from . import mujoco_batch16_status as target

@pytest.fixture
def evidence(monkeypatch):
    def proof(name,**kw):return dict(passed=True,sources_sha256={str(target.ROOT/'tt_isaac'/name):'hash'},**kw)
    reports={
      'batch16-solver-opt-v1':proof('mujoco_batch16_solver_audit.py',batch_size=16,environments=48,distinct_cases=33,all_outputs_bit_exact=True,fields=list(range(15)),full_force_rows=37521,constraint_replays=3,fused_replays=24),
      'batch16-fallback-v1':proof('mujoco_batch16_fallback_audit.py',batch_size=16,scenarios=22,environments=352,individual_fallback_lanes=16,overflow_contacts=[65,80],unaffected_lanes_bit_exact=True,recovery_bit_exact=True,full_constraint_replays=42,compact_constraint_replays=21,trace_allocation_tracking=True,physics_cpu_fallback=False),
      'batch16-world-v1':proof('mujoco_batch16_world_audit.py',batch_size=16,steps=64,environments=1024,distinct_initial_states=4,bit_exact_batch4=True,independent_original_c_verified=True,trace_allocation_tracking=True,maximum_qpos_error=1e-6,maximum_qvel_error=1e-4,trace_replays=[64]*6+[63,433,28,156])}
    monkeypatch.setattr(target,'read_json',lambda p,default:deepcopy(reports.get((p.parent.name,p.name),reports.get(p.parent.name,{}))))
    monkeypatch.setattr(target,'digest',lambda p:'hash');monkeypatch.setattr(target,'closed',lambda sources:True)
    return reports

def test_trajectory_does_not_claim_throughput_or_completion(evidence):
    s=target.status('/unused');assert s['component_verified'] and s['mixed_routing_verified'] and s['trajectory_verified']
    assert s['environments']==1024 and s['distinct_initial_states']==4
    assert not s['measurement_verified'] and not s['cpu_speedup_verified'] and not s['complete_batched_physics_verified']

@pytest.mark.parametrize('name,field,value',[
('batch16-solver-opt-v1','passed',False),('batch16-solver-opt-v1','all_outputs_bit_exact',False),('batch16-solver-opt-v1','fields',[]),
('batch16-fallback-v1','individual_fallback_lanes',4),('batch16-fallback-v1','overflow_contacts',[65]),('batch16-fallback-v1','recovery_bit_exact',False),('batch16-fallback-v1','physics_cpu_fallback',True),
('batch16-world-v1','distinct_initial_states',16),('batch16-world-v1','trace_replays',[]),('batch16-world-v1','maximum_qvel_error',.002),('batch16-world-v1','independent_original_c_verified',False)])
def test_incomplete_evidence_cannot_promote_trajectory(evidence,name,field,value):
    evidence[name][field]=value
    assert not target.status('/unused')['trajectory_verified']

def test_changed_source_fails_closed(evidence,monkeypatch):
    monkeypatch.setattr(target,'closed',lambda sources:False)
    assert not target.status('/unused')['component_verified']


def add_timing(reports):
    modes=('serial','parallel4','parallel16');seconds={'serial':.1,'parallel4':.04,'parallel16':.02}
    name='batch16-world-timing-v1'
    reports[name]=dict(passed=True,sources_sha256={str(target.ROOT/'tt_isaac/mujoco_batch16_world_timing.py'):'hash'},matched_accuracy_verified=True,batch_size=16,steps=64,native_trials=3,cpu_trials=9,maximum_qpos_error=1e-6,maximum_qvel_error=1e-4,native_median_seconds=10.,cpu_median_seconds=seconds,cpu_speedup_ratio=.002,cpu_speedup_verified=False,native_environment_steps_per_second=102.4,cpu_environment_steps_per_second={m:1024/v for m,v in seconds.items()})
    reports[(name,'native.json')]=dict(records=[dict(trial=i,seconds=10.) for i in range(3)])
    reports[(name,'cpu.json')]=dict(records=[dict(mode=m,trial=i,seconds=seconds[m]) for m in modes for i in range(3)])
    return reports[name]


def test_measured_slowdown_remains_visible(evidence):
    add_timing(evidence);s=target.status('/unused')
    assert s['measurement_verified'] and s['native_environment_steps_per_second']==102.4 and not s['cpu_speedup_verified']


@pytest.mark.parametrize('field,value',[('cpu_speedup_verified',True),('cpu_speedup_ratio',2.),('native_median_seconds',.01),('native_environment_steps_per_second',999999.),('cpu_trials',6)])
def test_inconsistent_measurement_rejected(evidence,field,value):
    add_timing(evidence)[field]=value
    assert not target.status('/unused')['measurement_verified']
